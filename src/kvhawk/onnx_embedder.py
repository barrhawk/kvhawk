"""Zero-PyTorch ONNX Runtime INT8 CPU Embedder and Dense INT8 Vector Store."""
from __future__ import annotations

import json
import os
import platform
import re
import tempfile
import threading
import zlib
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def _load_hf_tokenizer(tok_path: Path, max_tokens: int) -> Any:
    """Load a HuggingFace `Tokenizer` across `<1.0` and `>=1.0` APIs with truncation and no padding."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    if hasattr(tok, "enable_truncation"):
        tok.enable_truncation(max_length=max_tokens)
        if hasattr(tok, "no_padding"):
            tok.no_padding()
        return tok

    # `tokenizers >= 1.0.0` replaced mutator methods with config objects + `.compile()`.
    from tokenizers import Truncation

    tok.truncation = Truncation(max_length=max_tokens)
    tok.padding = None
    return tok.compile()


def _is_offline_env() -> bool:
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "KVHAWK_OFFLINE"):
        val = str(os.environ.get(var, "")).strip().lower()
        if val in ("1", "true", "yes", "on"):
            return True
    return False


def _is_explicit_local_path(raw_id: str) -> bool:
    """Return True if `raw_id` refers to an explicit filesystem path rather than an HF `org/repo` ID."""
    s = str(raw_id or "").strip()
    if not s:
        return False
    expanded = Path(s).expanduser()
    if expanded.exists():
        return True
    if os.path.isabs(s) or expanded.is_absolute():
        return True
    if s.startswith(("/", "\\", "./", ".\\", "../", "..\\", "~")):
        return True
    if len(s) >= 2 and s[1] == ":" and s[0].isalpha():
        return True
    if "\\" in s:
        return True
    parts = [p for p in s.split("/") if p]
    return len(parts) > 2


def _local_model_cache_dir(repo_id: str, *, prefer_fp16_gpu: bool = False) -> Path | None:
    """Resolve a pre-staged local model directory under KVHAWK_MODEL_CACHE / KVHAWK_CACHE / ~/.cache/kvhawk/models / KVHAWK_ONNX_CACHE."""
    raw = str(repo_id or "").strip().rstrip("/")
    if not raw or _is_explicit_local_path(raw):
        return None
    dirname = raw.rsplit("/", 1)[-1].strip()
    if not dirname or dirname in (".", ".."):
        return None

    roots: list[Path] = []
    env_model_cache = os.environ.get("KVHAWK_MODEL_CACHE", "").strip()
    if env_model_cache:
        mc = Path(env_model_cache).expanduser()
        roots.append(mc / "models" / dirname)
        roots.append(mc / dirname)
    else:
        roots.append(_safe_cache_dir("KVHAWK_MODEL_CACHE", "kvhawk") / "models" / dirname)
    roots.append(_safe_cache_dir("KVHAWK_CACHE", "kvhawk") / "models" / dirname)
    try:
        roots.append(Path.home() / ".cache" / "kvhawk" / "models" / dirname)
    except RuntimeError:
        pass
    onnx_cache = _safe_cache_dir("KVHAWK_ONNX_CACHE", "kvhawk_onnx_int8")
    roots.append(onnx_cache / "models" / dirname)
    roots.append(onnx_cache / dirname)

    cands = _select_onnx_candidates(prefer_fp16_gpu=prefer_fp16_gpu, model_id=raw)
    seen: set[Path] = set()
    for cand in roots:
        if cand in seen:
            continue
        seen.add(cand)
        if not cand.is_dir():
            continue
        has_tok = (cand / "tokenizer.json").is_file() or (cand / "onnx" / "tokenizer.json").is_file()
        if has_tok and any((cand / c).is_file() for c in cands):
            return cand
    return None


def has_local_onnx_model(model_id: str | None) -> bool:
    """Return True if an ONNX embedding model is available locally without network downloads."""
    try:
        resolved_id, _ = resolve_onnx_model_spec(model_id)
        if resolved_id == "hash_int8_test":
            return True
        cands = _select_onnx_candidates(prefer_fp16_gpu=False, model_id=resolved_id)
        expanded = Path(resolved_id).expanduser()
        if expanded.is_dir():
            has_tok = (expanded / "tokenizer.json").is_file() or (expanded / "onnx" / "tokenizer.json").is_file()
            return has_tok and any((expanded / c).is_file() for c in cands)
        if _is_explicit_local_path(resolved_id):
            return False
        try:
            from huggingface_hub import hf_hub_download

            tok_p: Path | None = None
            for tok_cand in ("tokenizer.json", "onnx/tokenizer.json"):
                try:
                    p = Path(hf_hub_download(resolved_id, tok_cand, local_files_only=True))
                    if p.is_file():
                        tok_p = p
                        break
                except Exception:
                    continue
            if tok_p is not None:
                for cand in cands:
                    try:
                        onnx_p = Path(hf_hub_download(resolved_id, cand, local_files_only=True))
                        if onnx_p.is_file():
                            return True
                    except Exception:
                        continue
        except Exception:
            pass
        if _local_model_cache_dir(resolved_id, prefer_fp16_gpu=False) is not None:
            return True
    except Exception:
        return False
    return False


def _safe_cache_dir(env_var: str, subdir: str) -> Path:
    val = os.environ.get(env_var)
    if val:
        return Path(val)
    try:
        return Path.home() / ".cache" / subdir
    except RuntimeError:
        return Path(tempfile.gettempdir()) / subdir

DEFAULT_ONNX_MODEL = "Xenova/bge-small-en-v1.5"
DEFAULT_ONNX_MAX_TOKENS = 512
DEFAULT_RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANKER_MAX_TOKENS = 256
QUANT_DTYPE_INT8 = "int8_sym_f16scale"

ONNX_MODEL_PRESETS: dict[str, tuple[str, int]] = {
    "bge-small": ("Xenova/bge-small-en-v1.5", 512),
    "arctic-xs": ("Snowflake/snowflake-arctic-embed-xs", 512),
    "arctic-s": ("Snowflake/snowflake-arctic-embed-s", 512),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", 128),
    "code": ("jinaai/jina-embeddings-v2-base-code", 512),
    "lean": ("hawktalktech/hawk-embed-lean4-32m-v2", 512),
    "lean4": ("hawktalktech/hawk-embed-lean4-32m-v2", 512),
    "lean-v2": ("hawktalktech/hawk-embed-lean4-32m-v2", 512),
    "lean4-v2": ("hawktalktech/hawk-embed-lean4-32m-v2", 512),
    "hawk-lean4-v2": ("hawktalktech/hawk-embed-lean4-32m-v2", 512),
    "mathlib": ("hawktalktech/hawk-embed-lean4-32m-v2", 512),
    "hawk-lean": ("hawktalktech/hawk-embed-lean4-32m-v2", 512),
    "lean-v1": ("hawktalktech/hawk-embed-lean4-32m", 256),
}
ONNX_MODELS = ONNX_MODEL_PRESETS

_LEAN_V1_MODEL_META: dict[str, object] = {
    "repo_id": "hawktalktech/hawk-embed-lean4-32m",
    "onnx_file": "onnx/model_dense_fp16.onnx",
    "max_tokens": 256,
    "vector_dim": 384,
    "dim": 384,
    "mrl_dim": 256,
    "matryoshka_dims": (384, 256, 128),
    "quant_dtype": "fp16",
    "pooling": "mean",
    "domain": "lean4",
    "unk_rate_lean4_unicode": "0.000%",
}

_LEAN_V2_MODEL_META: dict[str, object] = {
    "repo_id": "hawktalktech/hawk-embed-lean4-32m-v2",
    "onnx_file": "onnx/model_dense_fp16.onnx",
    "max_tokens": 512,
    "vector_dim": 384,
    "dim": 384,
    "mrl_dim": 256,
    "matryoshka_dims": (384, 256, 128),
    "quant_dtype": "fp16",
    "pooling": "mean",
    "domain": "lean4",
    "input_format": "goal_first",
    "unk_rate_lean4_unicode": "0.000%",
}

ONNX_MODEL_METADATA: dict[str, dict[str, object]] = {
    "bge-small": {
        "repo_id": "Xenova/bge-small-en-v1.5",
        "max_tokens": 512,
        "vector_dim": 384,
        "quant_dtype": QUANT_DTYPE_INT8,
        "pooling": "cls",
        "domain": "general",
    },
    "arctic-xs": {
        "repo_id": "Snowflake/snowflake-arctic-embed-xs",
        "max_tokens": 512,
        "vector_dim": 384,
        "quant_dtype": QUANT_DTYPE_INT8,
        "pooling": "cls",
        "domain": "general",
    },
    "arctic-s": {
        "repo_id": "Snowflake/snowflake-arctic-embed-s",
        "max_tokens": 512,
        "vector_dim": 384,
        "quant_dtype": QUANT_DTYPE_INT8,
        "pooling": "cls",
        "domain": "general",
    },
    "minilm": {
        "repo_id": "sentence-transformers/all-MiniLM-L6-v2",
        "max_tokens": 128,
        "vector_dim": 384,
        "quant_dtype": QUANT_DTYPE_INT8,
        "pooling": "mean",
        "domain": "general",
    },
    "code": {
        "repo_id": "jinaai/jina-embeddings-v2-base-code",
        "max_tokens": 512,
        "vector_dim": 768,
        "quant_dtype": QUANT_DTYPE_INT8,
        "pooling": "mean",
        "domain": "code",
    },
    "lean": dict(_LEAN_V2_MODEL_META),
    "lean4": dict(_LEAN_V2_MODEL_META),
    "lean-v2": dict(_LEAN_V2_MODEL_META),
    "lean4-v2": dict(_LEAN_V2_MODEL_META),
    "hawk-lean4-v2": dict(_LEAN_V2_MODEL_META),
    "mathlib": dict(_LEAN_V2_MODEL_META),
    "hawk-lean": dict(_LEAN_V2_MODEL_META),
    "lean-v1": dict(_LEAN_V1_MODEL_META),
}

_ONNX_REPO_DEFAULT_MAX_TOKENS: dict[str, int] = {
    repo_id.lower(): max_t for repo_id, max_t in ONNX_MODEL_PRESETS.values()
}
_ONNX_REPO_DEFAULT_MAX_TOKENS["baai/bge-small-en-v1.5"] = 512

RERANKER_MODEL_PRESETS: dict[str, tuple[str, int]] = {
    "ms-marco-minilm": ("Xenova/ms-marco-MiniLM-L-6-v2", 256),
    "ms-marco-minilm-l2": ("Xenova/ms-marco-MiniLM-L-2-v2", 96),
    "fast-reranker": ("Xenova/ms-marco-MiniLM-L-2-v2", 96),
    "minilm-reranker": ("Xenova/ms-marco-MiniLM-L-6-v2", 256),
    "bge-reranker-base": ("Xenova/bge-reranker-base", 512),
    "bge-m3": ("BAAI/bge-reranker-v2-m3", 512),
    "bge-reranker-v2-m3": ("BAAI/bge-reranker-v2-m3", 512),
    "bge-m3-onnx": ("gpahal/bge-reranker-v2-m3-onnx-int8", 512),
}

_STRONG_CODE_RERANKER_TAGS = (
    "bge-reranker-v2-m3",
    "bge-reranker-v2",
    "bge-reranker-large",
    "qwen3-reranker",
    "bge_m3_hash_test",
)


def _inspect_local_onnx_dir(local_root: Path) -> dict[str, object]:
    """Read lightweight local ONNX metadata (`onnx/config.json`, `sentence_bert_config.json`) without network calls."""
    info: dict[str, object] = {}
    if not local_root.is_dir():
        return info
    onnx_cfg_p = local_root / "onnx" / "config.json"
    if onnx_cfg_p.is_file():
        try:
            cfg = json.loads(onnx_cfg_p.read_text(encoding="utf-8"))
            if isinstance(cfg, dict):
                schema = str(cfg.get("schema", "")).strip()
                arch = str(cfg.get("architecture", "")).strip()
                if schema.startswith("hawktalk.hawk_embed_lean4_v2") or arch == "HawkEmbedLean4V2":
                    info["domain"] = "lean4"
                    info["input_format"] = "goal_first"
                if isinstance(cfg.get("input_format"), str) and cfg["input_format"].strip():
                    info["input_format"] = cfg["input_format"].strip()
                if isinstance(cfg.get("dense_onnx_fp16"), str) and cfg["dense_onnx_fp16"].strip():
                    rel = cfg["dense_onnx_fp16"].strip()
                    info["onnx_file"] = rel if rel.startswith("onnx/") else f"onnx/{rel}"
                    info["quant_dtype"] = "fp16"
                if isinstance(cfg.get("dense_dim"), int) and int(cfg["dense_dim"]) > 0:
                    info["vector_dim"] = int(cfg["dense_dim"])
                if isinstance(cfg.get("mrl_dims"), list) and cfg["mrl_dims"]:
                    dims = tuple(int(d) for d in cfg["mrl_dims"] if isinstance(d, int) and int(d) > 0)
                    if dims:
                        info["matryoshka_dims"] = dims
                for k_len in ("max_length", "max_seq_length"):
                    if isinstance(cfg.get(k_len), int) and int(cfg[k_len]) > 0:
                        info["max_tokens"] = int(cfg[k_len])
                        break
        except Exception:
            pass
    if "max_tokens" not in info:
        sbert_p = local_root / "sentence_bert_config.json"
        if sbert_p.is_file():
            try:
                scfg = json.loads(sbert_p.read_text(encoding="utf-8"))
                if isinstance(scfg, dict) and isinstance(scfg.get("max_seq_length"), int) and int(scfg["max_seq_length"]) > 0:
                    info["max_tokens"] = int(scfg["max_seq_length"])
            except Exception:
                pass
    if "max_tokens" not in info:
        for tok_cand in (local_root / "onnx" / "tokenizer.json", local_root / "tokenizer.json"):
            if tok_cand.is_file():
                try:
                    tcfg = json.loads(tok_cand.read_text(encoding="utf-8"))
                    trunc = tcfg.get("truncation") if isinstance(tcfg, dict) else None
                    if isinstance(trunc, dict) and isinstance(trunc.get("max_length"), int) and int(trunc["max_length"]) > 0:
                        info["max_tokens"] = int(trunc["max_length"])
                        break
                except Exception:
                    pass
    return info


def resolve_onnx_model_spec(model_id: str | None, max_tokens: int | None = None) -> tuple[str, int]:
    raw = str(model_id or DEFAULT_ONNX_MODEL).strip()
    key = raw.lower()
    if key in ("default", "auto"):
        return DEFAULT_ONNX_MODEL, int(max_tokens) if max_tokens is not None else DEFAULT_ONNX_MAX_TOKENS
    if key in ONNX_MODEL_PRESETS:
        repo_id, default_max = ONNX_MODEL_PRESETS[key]
        return repo_id, int(max_tokens) if max_tokens is not None else default_max
    if key in _ONNX_REPO_DEFAULT_MAX_TOKENS:
        return raw, int(max_tokens) if max_tokens is not None else _ONNX_REPO_DEFAULT_MAX_TOKENS[key]
    if max_tokens is not None:
        return raw, int(max_tokens)
    expanded = Path(raw).expanduser()
    if expanded.is_dir():
        local_meta = _inspect_local_onnx_dir(expanded)
        if isinstance(local_meta.get("max_tokens"), int):
            return raw, int(local_meta["max_tokens"])
    if any(tag in key for tag in ("bge", "arctic", "e5", "nomic", "gte", "jina", "coderank", "code", "lean", "hawk-embed")):
        return raw, 512
    return raw, 128


def resolve_reranker_model_spec(
    model_id: str | bool | None,
    max_tokens: int | None = None,
) -> tuple[str, int] | None:
    if model_id is None or model_id is False:
        return None
    if model_id is True:
        return DEFAULT_RERANKER_MODEL, int(max_tokens) if max_tokens is not None else DEFAULT_RERANKER_MAX_TOKENS
    raw = str(model_id).strip()
    key = raw.lower()
    if not key or key in ("off", "none", "false", "0", "disabled"):
        return None
    if key in ("on", "true", "1", "auto", "default"):
        return DEFAULT_RERANKER_MODEL, int(max_tokens) if max_tokens is not None else DEFAULT_RERANKER_MAX_TOKENS
    if key == "cross-encoder/ms-marco-minilm-l-6-v2":
        # Map PyTorch-only HF repo ID cleanly to its pre-exported zero-PyTorch ONNX INT8 mirror unless local dir.
        if not Path(raw).is_dir():
            return DEFAULT_RERANKER_MODEL, int(max_tokens) if max_tokens is not None else DEFAULT_RERANKER_MAX_TOKENS
    if key in RERANKER_MODEL_PRESETS:
        repo_id, default_max = RERANKER_MODEL_PRESETS[key]
        return repo_id, int(max_tokens) if max_tokens is not None else default_max
    return raw, int(max_tokens) if max_tokens is not None else DEFAULT_RERANKER_MAX_TOKENS


def _physical_cpu_cores() -> int:
    """Detect physical core count cleanly on Linux & Apple Silicon without halving ARM P-cores."""
    if platform.system() == "Darwin":
        import subprocess

        for sysctl_key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
            try:
                proc = subprocess.run(
                    ["sysctl", "-n", sysctl_key],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                )
                val = int(proc.stdout.strip())
                if val > 0:
                    return val
            except Exception:
                pass
        return max(1, os.cpu_count() or 4)
    try:
        raw = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        pairs: set[tuple[str, str]] = set()
        phys_id = "0"
        for line in raw.splitlines():
            if line.startswith("physical id"):
                phys_id = line.split(":", 1)[1].strip()
            elif line.startswith("core id"):
                pairs.add((phys_id, line.split(":", 1)[1].strip()))
        if pairs:
            return max(1, len(pairs))
    except OSError:
        pass
    return max(1, (os.cpu_count() or 4) // 2)


def _parse_cpulist_count(raw: str) -> int:
    """Count logical CPU IDs in a Linux sysfs cpulist string such as '0-11' or '0,2,4-7'."""
    total = 0
    for part in str(raw or "").strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            try:
                lo, hi = int(lo_s), int(hi_s)
                if hi >= lo:
                    total += (hi - lo + 1)
            except ValueError:
                continue
        else:
            try:
                int(part)
                total += 1
            except ValueError:
                continue
    return total


def _cpu_flags() -> set[str]:
    try:
        raw = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        for line in raw.splitlines():
            if line.lower().startswith("flags") or line.lower().startswith("features"):
                return set(line.split(":", 1)[1].strip().lower().split())
    except OSError:
        pass
    return set()


def detect_intel_hardware() -> dict[str, object]:
    """Inspect Linux/x86 Intel hybrid P/E topology, AVX-VNNI ISA, and Iris Xe / Intel iGPU availability."""
    flags = _cpu_flags()
    has_avx_vnni = ("avx_vnni" in flags) or ("avx512_vnni" in flags)
    has_avx2 = "avx2" in flags
    phys_total = _physical_cpu_cores()

    # Linux exposes Intel hybrid topology under /sys/devices/cpu_core (P-cores) and /sys/devices/cpu_atom (E-cores).
    p_logical = 0
    e_logical = 0
    try:
        p_path = Path("/sys/devices/cpu_core/cpus")
        e_path = Path("/sys/devices/cpu_atom/cpus")
        if p_path.is_file() and e_path.is_file():
            p_logical = _parse_cpulist_count(p_path.read_text(encoding="utf-8", errors="replace"))
            e_logical = _parse_cpulist_count(e_path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        pass

    is_intel_hybrid = p_logical > 0 and e_logical > 0
    # Intel P-cores have 2-way SMT (logical / 2), E-cores are 1 thread/core.
    p_physical = max(1, p_logical // 2) if p_logical >= 2 else p_logical
    e_physical = e_logical

    # Detect Intel iGPU (PCI vendor 0x8086) and whether /dev/dri/renderD* is read/write accessible for OpenCL/LevelZero.
    intel_igpu = False
    intel_gpu_device_ids: list[str] = []
    try:
        drm_root = Path("/sys/class/drm")
        if drm_root.is_dir():
            for card in sorted(drm_root.glob("card[0-9]*")):
                if "-" in card.name:
                    continue
                v_path = card / "device" / "vendor"
                if v_path.is_file():
                    vendor = v_path.read_text(encoding="utf-8", errors="replace").strip().lower()
                    if vendor == "0x8086":
                        intel_igpu = True
                        d_path = card / "device" / "device"
                        if d_path.is_file():
                            intel_gpu_device_ids.append(
                                d_path.read_text(encoding="utf-8", errors="replace").strip().lower()
                            )
    except OSError:
        pass

    render_nodes: list[str] = []
    render_rw = False
    try:
        dri_root = Path("/dev/dri")
        if dri_root.is_dir():
            for rn in sorted(dri_root.glob("renderD*")):
                render_nodes.append(str(rn))
                if os.access(rn, os.R_OK | os.W_OK):
                    render_rw = True
    except OSError:
        pass

    return {
        "is_intel_hybrid": bool(is_intel_hybrid),
        "physical_cores": int(phys_total),
        "p_cores_physical": int(p_physical),
        "e_cores_physical": int(e_physical),
        "has_avx2": bool(has_avx2),
        "has_avx_vnni": bool(has_avx_vnni),
        "intel_igpu_detected": bool(intel_igpu),
        "intel_gpu_device_ids": intel_gpu_device_ids,
        "render_nodes": render_nodes,
        "intel_render_rw": bool(intel_igpu and render_rw),
    }


def _recommended_cpu_threads(hw: dict[str, object] | None = None) -> int:
    """Choose optimal ORT intra-op thread count without SMT thrash or hybrid P/E barrier stalls."""
    env_t = os.environ.get("KVHAWK_NUM_THREADS")
    if env_t:
        try:
            v = int(env_t)
            if v > 0:
                return v
        except ValueError:
            pass
    info = hw if hw is not None else detect_intel_hardware()
    phys = max(1, int(info.get("physical_cores", _physical_cpu_cores())))
    if info.get("is_intel_hybrid"):
        p_phys = int(info.get("p_cores_physical", 0))
        e_phys = int(info.get("e_cores_physical", 0))
        # Empirically tuned on Raptor Lake i7-1370P (6P+8E: th=10 hits 110.7 chunks/s vs 94.4 at th=6
        # and 86.3 at th=12): use all P-cores plus up to 4 E-cores without SMT/all-E barrier stalls.
        if p_phys > 0:
            return max(p_phys, min(phys, p_phys + min(4, e_phys)))
    return phys


def _resolve_onnx_model_metadata(
    model_id: str | None,
    resolved_id: str | None = None,
) -> dict[str, object] | None:
    """Look up `ONNX_MODEL_METADATA` by preset alias or canonical Hugging Face repo ID."""
    for candidate in (model_id, resolved_id):
        raw = str(candidate or "").strip().lower()
        if not raw:
            continue
        if raw in ONNX_MODEL_METADATA:
            return ONNX_MODEL_METADATA[raw]
        for meta in ONNX_MODEL_METADATA.values():
            if str(meta.get("repo_id", "")).strip().lower() == raw:
                return meta
    return None


def _preferred_onnx_file(model_id: str | None) -> str | None:
    meta = _resolve_onnx_model_metadata(model_id)
    if meta and isinstance(meta.get("onnx_file"), str):
        return str(meta["onnx_file"])
    if model_id:
        expanded = Path(str(model_id)).expanduser()
        if expanded.is_dir():
            local_meta = _inspect_local_onnx_dir(expanded)
            if isinstance(local_meta.get("onnx_file"), str):
                return str(local_meta["onnx_file"])
    return None


def _select_onnx_candidates(prefer_fp16_gpu: bool = False, model_id: str | None = None) -> list[str]:
    """Choose best ONNX model artifact for the target execution provider & host ISA.

    Intel Iris Xe (OpenVINO GPU EP) achieves peak EU throughput on clean FP16/FP32 graphs
    (compiled to native Xe-LP FP16/DP4a kernels), whereas x86 `quint8_avx2` `MatMulInteger`
    ops frequently fall back to CPU. Conversely, x86 AVX2 / AVX-VNNI CPU EPs peak on `quint8_avx2`.
    """
    pref_file = _preferred_onnx_file(model_id)
    if prefer_fp16_gpu:
        cands = ([pref_file] if pref_file else []) + [
            "onnx/model_fp16.onnx",
            "onnx/model.onnx",
            "model.onnx",
            "onnx/model_dense_fp16.onnx",
            "model_dense_fp16.onnx",
            "model_fp16.onnx",
            "onnx/model_quantized.onnx",
            "onnx/model_int8.onnx",
            "onnx/model_quint8_avx2.onnx",
        ]
        seen: set[str] = set()
        return [c for c in cands if not (c in seen or seen.add(c))]

    arch = platform.machine().lower()
    flags = _cpu_flags()
    if arch in ("aarch64", "arm64"):
        cands_arm = ([pref_file] if pref_file else []) + [
            "onnx/model_qint8_arm64.onnx",
            "onnx/model_quantized.onnx",
            "onnx/model_int8.onnx",
            "onnx/model.onnx",
            "model.onnx",
            "onnx/model_dense_fp16.onnx",
            "model_dense_fp16.onnx",
            "onnx/model_fp16.onnx",
            "model_fp16.onnx",
        ]
        seen_arm: set[str] = set()
        return [c for c in cands_arm if not (c in seen_arm or seen_arm.add(c))]
    cands: list[str] = [pref_file] if pref_file else []
    if "avx512_vnni" in flags:
        cands.extend(["onnx/model_qint8_avx512_vnni.onnx", "onnx/model_qint8_avx512.onnx"])
    elif "avx512f" in flags:
        cands.append("onnx/model_qint8_avx512.onnx")
    if "avx_vnni" in flags or "avx2" in flags:
        cands.append("onnx/model_quint8_avx2.onnx")
    cands.extend([
        "onnx/model_quantized.onnx",
        "onnx/model_int8.onnx",
        "onnx/model_quint8_avx2.onnx",
        "onnx/model.onnx",
        "model.onnx",
        "onnx/model_dense_fp16.onnx",
        "model_dense_fp16.onnx",
        "onnx/model_fp16.onnx",
        "model_fp16.onnx",
    ])
    seen_cpu: set[str] = set()
    return [c for c in cands if not (c in seen_cpu or seen_cpu.add(c))]


_LEAN_DECL_CLASS_RE = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|unsafe|partial|local|scoped|meta)\s+)*(?:class|structure)\b"
)
_LEAN_DECL_HEADER_RE = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|unsafe|partial|local|scoped|meta)\s+)*"
    r"(?:theorem|lemma|def|abbrev|instance|axiom|opaque|inductive|class|structure)\b\s*([^\s:({\[⦃]*)"
)
_LEAN_LEGACY_VIEW_RE = re.compile(
    r"^\[NAME\]\s*(?P<name>.*?)\n\[HYPOTHESES\]\s*(?P<hyps>.*?)\n\[CONCLUSION\]\s*(?P<concl>.*?)\n\[NAMESPACE\]\s*(?P<ns>.*)$",
    re.DOTALL,
)
_KVHAWK_BC_LINE_RE = re.compile(r"^\[FILE:\s*([^|\]]+?)(?:\s*\|\s*SYM:\s*([^|\]]+?))?(?:\s*\|[^\]]*)?\]\s*$")
_KVHAWK_HDR_LINE_RE = re.compile(
    r"^/\*\s*===\s*FILE:\s*(.+?):(\d+)-(\d+)(?:\s*\|\s*([^(=]+?)(?:\s*\([^)]*\))?)?\s*===\s*\*/\s*$"
)


def sanitize_embed_text(text: Any) -> str:
    """Coerce input to valid UTF-8, replacing lone surrogates and stripping NUL bytes."""
    if text is None:
        return ""
    s = text if isinstance(text, str) else str(text)
    return s.encode("utf-8", errors="replace").decode("utf-8").replace("\x00", "")


def _strip_lean_proof_body(code: str) -> str:
    if not code:
        return ""
    stripped = code.strip()
    if _LEAN_DECL_CLASS_RE.match(stripped):
        return " ".join(stripped.split())
    m_by = re.search(r":=\s*by\b", stripped)
    if m_by:
        return " ".join(stripped[: m_by.start()].strip().split())

    dp = db = dc = 0
    in_str = False
    i = 0
    n = len(stripped)
    while i < n:
        ch = stripped[i]
        nxt = stripped[i + 1] if i + 1 < n else ""
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch in ("[", "⦃"):
            db += 1
        elif ch in ("]", "⦄") and db > 0:
            db -= 1
        elif ch == "{":
            dc += 1
        elif ch == "}" and dc > 0:
            dc -= 1
        elif dp == 0 and db == 0 and dc == 0 and ch == ":" and nxt == "=":
            stripped = stripped[:i].strip()
            break
        i += 1
    return " ".join(stripped.split())


def _split_lean_top_level_colon(sig: str) -> tuple[str, str]:
    dp = db = dc = 0
    in_str = False
    n = len(sig)
    i = 0
    while i < n:
        ch = sig[i]
        nxt = sig[i + 1] if i + 1 < n else ""
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch in ("[", "⦃"):
            db += 1
        elif ch in ("]", "⦄") and db > 0:
            db -= 1
        elif ch == "{":
            dc += 1
        elif ch == "}" and dc > 0:
            dc -= 1
        elif dp == 0 and db == 0 and dc == 0 and ch == ":" and nxt != "=":
            return sig[:i].strip(), sig[i + 1 :].strip()
        i += 1
    return sig.strip(), ""


def _infer_lean_namespace(full_name: str, namespace: str, path: str) -> str:
    ns = sanitize_embed_text(namespace).strip()
    if not ns and full_name and "." in full_name:
        ns = full_name.rsplit(".", 1)[0]
    p = sanitize_embed_text(path).strip()
    if ns and p:
        return f"{ns} | {p}"
    return ns or p or "Mathlib"


def format_goal_first_fields(conclusion: str, namespace: str, name: str, hypotheses: str) -> str:
    """Format canonical newline-separated Goal-First text for `hawk-embed-lean4-32m-v2`."""
    c = " ".join(sanitize_embed_text(conclusion).split()) or "True"
    ns = " ".join(sanitize_embed_text(namespace).split()) or "Mathlib"
    nm = " ".join(sanitize_embed_text(name).split()) or "anonymous"
    hy = " ".join(sanitize_embed_text(hypotheses).split()) or "none"
    return (
        f"[CONCLUSION] {c}\n"
        f"[NAMESPACE] {ns}\n"
        f"[NAME] {nm}\n"
        f"[HYPOTHESES] {hy}"
    )


def format_goal_first_query(
    state_before: str,
    theorem_full_name: str = "",
    file_path: str = "",
    max_state_chars: int = 1800,
) -> str:
    """Format a Lean 4 tactic state or query into the canonical Goal-First envelope."""
    s = sanitize_embed_text(state_before).strip()
    if s.startswith("[CONCLUSION]") and "\n[NAMESPACE]" in s:
        return s
    m_leg = _LEAN_LEGACY_VIEW_RE.match(s)
    if m_leg:
        return format_goal_first_fields(
            m_leg.group("concl"), m_leg.group("ns"), m_leg.group("name"), m_leg.group("hyps")
        )

    if len(s) > max_state_chars:
        s = s[-max_state_chars:]

    if "⊢" in s:
        hyp_part, goal_part = s.split("⊢", 1)
        hyps = " ; ".join(line.strip() for line in hyp_part.splitlines() if line.strip())
        goal = " ".join(goal_part.split())
    else:
        hyps = ""
        goal = " ".join(s.split())

    thm = sanitize_embed_text(theorem_full_name).strip()
    ns_view = _infer_lean_namespace(thm, "", file_path)
    name_view = thm if thm else (goal[:64] if goal else "tactic_goal")
    return format_goal_first_fields(goal or "True", ns_view, name_view, hyps or "none")


def _unwrap_kvhawk_chunk_text(s: str) -> tuple[str, str, str, str]:
    """Strip synthetic KVHawk breadcrumb/chunk headers when formatting workspace chunks as Goal-First premises."""
    lines = s.splitlines()
    idx = 0
    found_hdr = False
    path = ""
    sym = ""
    ns = ""

    if idx < len(lines):
        m_bc = _KVHAWK_BC_LINE_RE.match(lines[idx].strip())
        if m_bc:
            found_hdr = True
            path = m_bc.group(1).strip()
            if m_bc.group(2):
                sym = m_bc.group(2).strip()
            idx += 1

    if idx < len(lines):
        m_hd = _KVHAWK_HDR_LINE_RE.match(lines[idx].strip())
        if m_hd:
            found_hdr = True
            if not path:
                path = m_hd.group(1).strip()
            if not sym and m_hd.group(4):
                sym = m_hd.group(4).strip().replace("::", ".")
            idx += 1

    if not found_hdr:
        return s, "", "", ""

    in_block_comment = False
    while idx < len(lines):
        st = lines[idx].strip()
        if in_block_comment:
            if "-/" in st:
                in_block_comment = False
            idx += 1
            continue
        if not st or st.startswith("--"):
            if st.startswith("-- source:"):
                m_src = re.match(r"^--\s*source:\s*([^|]+?)\s*(?:\|\s*sym:\s*(.+))?$", st)
                if m_src:
                    path = m_src.group(1).strip()
                    if m_src.group(2):
                        sym = m_src.group(2).strip()
            idx += 1
            continue
        if st.startswith("/-"):
            if "-/" not in st[2:]:
                in_block_comment = True
            idx += 1
            continue
        if st.startswith("namespace "):
            ns_cand = st[len("namespace ") :].strip().split()[0]
            if not ns:
                ns = ns_cand
            idx += 1
            continue
        break

    body = "\n".join(lines[idx:]).strip()
    return (body or s), sym, ns, path


def format_goal_first_premise(
    raw: dict[str, Any] | str,
    *,
    full_name: str = "",
    file_path: str = "",
    max_sig_chars: int = 1200,
) -> str:
    """Format a Lean 4 premise (dict, declaration string, or KVHawk chunk) into canonical Goal-First."""
    if isinstance(raw, str):
        s = sanitize_embed_text(raw).strip()
        if s.startswith("[CONCLUSION]") and "\n[NAMESPACE]" in s:
            return s
        m_leg = _LEAN_LEGACY_VIEW_RE.match(s)
        if m_leg:
            return format_goal_first_fields(
                m_leg.group("concl"), m_leg.group("ns"), m_leg.group("name"), m_leg.group("hyps")
            )
        s_clean, hdr_sym, hdr_ns, hdr_path = _unwrap_kvhawk_chunk_text(s)
        sig = _strip_lean_proof_body(s_clean)[:max_sig_chars]
        hdr = _LEAN_DECL_HEADER_RE.match(sig)
        decl_nm = hdr.group(1).strip() if (hdr and hdr.group(1)) else ""
        fn = sanitize_embed_text(full_name).strip() or hdr_sym or (
            f"{hdr_ns}.{decl_nm}" if (hdr_ns and decl_nm and "." not in decl_nm) else decl_nm
        )
        binders, concl = _split_lean_top_level_colon(sig)
        hyps = binders[hdr.end() :].strip() if hdr else binders
        if not hyps and "→" in concl:
            parts = [p.strip() for p in concl.split("→") if p.strip()]
            if len(parts) > 1:
                hyps = " -> ".join(parts[:-1])
                concl = parts[-1]
        concl_view = concl or sig or fn or "True"
        ns = _infer_lean_namespace(fn, hdr_ns, file_path or hdr_path)
        return format_goal_first_fields(concl_view, ns, fn or "anonymous", hyps or "none")

    fmt_existing = raw.get("formatted_text")
    if isinstance(fmt_existing, str) and fmt_existing.strip().startswith("[CONCLUSION]"):
        return sanitize_embed_text(fmt_existing).strip()

    fn = sanitize_embed_text(
        raw.get("full_name") or raw.get("name") or raw.get("symbol") or full_name
    ).strip()
    code_raw = sanitize_embed_text(raw.get("code") or raw.get("signature") or raw.get("text") or "").strip()
    if code_raw.startswith("[CONCLUSION]") and "\n[NAMESPACE]" in code_raw:
        return code_raw
    path = sanitize_embed_text(raw.get("path") or raw.get("file_path") or raw.get("file") or file_path).strip()
    concl_head = sanitize_embed_text(raw.get("conclusion_head") or raw.get("conclusion") or "").strip()
    ns_raw = sanitize_embed_text(raw.get("namespace") or "").strip()
    raw_attrs = raw.get("attributes") or raw.get("attrs")
    if raw_attrs is None:
        attrs = ""
    elif isinstance(raw_attrs, str):
        attrs = " ".join(raw_attrs.split())
    elif isinstance(raw_attrs, (list, tuple)):
        attrs = " ".join(str(x).strip() for x in raw_attrs if str(x).strip())
    else:
        attrs = str(raw_attrs).strip()

    sig = _strip_lean_proof_body(code_raw)[:max_sig_chars]
    hdr_match = _LEAN_DECL_HEADER_RE.match(sig)
    if not fn and hdr_match and hdr_match.group(1):
        fn = hdr_match.group(1).strip()

    binders_raw, concl_body = _split_lean_top_level_colon(sig)
    hyps = binders_raw[hdr_match.end() :].strip() if hdr_match else binders_raw
    if not hyps and "→" in concl_body:
        parts = [p.strip() for p in concl_body.split("→") if p.strip()]
        if len(parts) > 1:
            hyps = " -> ".join(parts[:-1])
            concl_body = parts[-1]

    if concl_head and concl_body and concl_head not in concl_body:
        concl_view = f"{concl_head} | {concl_body}"
    else:
        concl_view = concl_body or concl_head or sig or fn or "True"

    name_view = f"{fn} @[{attrs}]" if attrs else (fn or "anonymous")
    ns_view = _infer_lean_namespace(fn, ns_raw, path)
    return format_goal_first_fields(concl_view, ns_view, name_view, hyps or "none")


def slice_mrl(
    embeddings: np.ndarray,
    dim: int,
    allowed_dims: tuple[int, ...] = (),
) -> np.ndarray:
    """Truncate embeddings to Matryoshka dimension ``dim`` and L2 re-normalize to float32."""
    target_dim = int(dim)
    if target_dim <= 0:
        raise ValueError(f"Unsupported Matryoshka dim={target_dim}; expected positive integer")
    if allowed_dims and target_dim not in allowed_dims:
        raise ValueError(f"Unsupported Matryoshka dim={target_dim}; expected one of {allowed_dims}")
    arr = np.asarray(embeddings, dtype=np.float32)
    if target_dim > arr.shape[-1]:
        raise ValueError(f"Requested dim={target_dim} exceeds model output dim={arr.shape[-1]}")
    if target_dim < arr.shape[-1]:
        arr = arr[..., :target_dim]
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32, copy=False)


class OnnxInt8Embedder:
    """Zero-PyTorch embedder backed by ONNX Runtime (CPU AVX-VNNI / Intel Iris Xe OpenVINO / Apple CoreML)."""

    def __init__(
        self,
        model_id: str | None = None,
        max_tokens: int | None = None,
        num_threads: int | None = None,
        use_coreml: bool = False,
        accelerator: str | None = None,
        openvino_device: str | None = None,
        openvino_cache_dir: str | Path | None = None,
        batch_size: int | None = None,
        dim: int | None = None,
    ):
        resolved_id, resolved_max = resolve_onnx_model_spec(model_id, max_tokens)
        self.model_id = resolved_id
        self.is_hash_test = self.model_id == "hash_int8_test"
        self.max_tokens = max(16, int(resolved_max))
        self._hw = detect_intel_hardware()
        self.num_threads = int(num_threads) if num_threads is not None else _recommended_cpu_threads(self._hw)
        self.use_coreml = bool(use_coreml)
        raw_acc = str(accelerator if accelerator is not None else os.environ.get("KVHAWK_ACCELERATOR", "auto")).strip().lower()
        if raw_acc == "iris_xe" or raw_acc == "iris-xe":
            raw_acc = "openvino"
        if raw_acc not in ("auto", "cpu", "openvino", "coreml"):
            raise ValueError(f"Unsupported accelerator={raw_acc!r}; expected auto, cpu, openvino, or coreml.")
        if self.use_coreml and raw_acc == "auto":
            raw_acc = "coreml"
        self.accelerator = raw_acc
        raw_ov_dev = openvino_device if openvino_device is not None else os.environ.get("KVHAWK_OPENVINO_DEVICE", "GPU")
        self.openvino_device = str(raw_ov_dev or "GPU").strip().upper()
        self.openvino_cache_dir = Path(
            openvino_cache_dir
            if openvino_cache_dir is not None
            else _safe_cache_dir("KVHAWK_OV_CACHE", "kvhawk_ov_cache")
        )
        self._explicit_batch_size = int(batch_size) if batch_size is not None and int(batch_size) > 0 else None
        low_id = self.model_id.lower()
        meta = _resolve_onnx_model_metadata(model_id, self.model_id)
        if not meta:
            local_dir_probe = Path(self.model_id).expanduser()
            if not local_dir_probe.is_dir():
                cached_dir_probe = _local_model_cache_dir(self.model_id, prefer_fp16_gpu=False)
                if cached_dir_probe is not None:
                    local_dir_probe = cached_dir_probe
            local_meta = _inspect_local_onnx_dir(local_dir_probe)
        else:
            local_meta = {}
        eff_meta: dict[str, object] = dict(local_meta)
        if meta:
            eff_meta.update(meta)

        if eff_meta.get("domain") is not None:
            self.domain: str | None = str(eff_meta["domain"])
        elif "lean4" in low_id or "hawk-embed-lean" in low_id:
            self.domain = "lean4"
        else:
            self.domain = None

        if isinstance(eff_meta.get("input_format"), str) and str(eff_meta["input_format"]).strip():
            self.input_format: str | None = str(eff_meta["input_format"]).strip()
        elif "lean4-32m-v2" in low_id or "lean-v2" in low_id:
            self.input_format = "goal_first"
        else:
            self.input_format = None

        if isinstance(eff_meta.get("quant_dtype"), str):
            self.quant_dtype = str(eff_meta["quant_dtype"])
        else:
            self.quant_dtype = QUANT_DTYPE_INT8

        raw_mrl = eff_meta.get("matryoshka_dims")
        if isinstance(raw_mrl, (tuple, list)) and raw_mrl:
            self.matryoshka_dims: tuple[int, ...] = tuple(int(d) for d in raw_mrl)
        else:
            self.matryoshka_dims = ()

        if self.is_hash_test:
            self.base_vector_dim = 128
        elif isinstance(eff_meta.get("vector_dim"), int):
            self.base_vector_dim = int(eff_meta["vector_dim"])
        else:
            self.base_vector_dim = 768 if "jina-embeddings-v2-base" in low_id else 384

        self._requested_dim: int | None = int(dim) if dim is not None else None
        if self._requested_dim is not None:
            if self._requested_dim <= 0:
                raise ValueError(f"Unsupported embedding dim={self._requested_dim}; expected positive integer")
            if self.matryoshka_dims and self._requested_dim not in self.matryoshka_dims:
                raise ValueError(
                    f"Unsupported Matryoshka dim={self._requested_dim} for {self.model_id!r}; expected one of {self.matryoshka_dims}"
                )
            if self._requested_dim > self.base_vector_dim:
                raise ValueError(
                    f"Requested dim={self._requested_dim} exceeds model base dim={self.base_vector_dim}"
                )
            self.vector_dim = self._requested_dim
        else:
            self.vector_dim = self.base_vector_dim

        self.onnx_variant = "hash_int8_test" if self.is_hash_test else "unloaded"
        if isinstance(eff_meta.get("pooling"), str):
            self.pooling_mode = str(eff_meta["pooling"])
        else:
            self.pooling_mode = "cls" if ("bge" in low_id or "arctic" in low_id) else "mean"
        self._lock = threading.Lock()
        self._tok = None
        self._sess = None
        self._input_names: set[str] = set()
        self._active_provider = "CPUExecutionProvider"
        self._active_device = "CPU"
        self._provider_fallback_reason: str | None = None

    def _wants_openvino_gpu(self, avail_eps: set[str]) -> bool:
        if "OpenVINOExecutionProvider" not in avail_eps:
            return False
        if self.accelerator == "openvino":
            return True
        if self.accelerator == "auto":
            # Empirically measured on X1 Yoga Gen 8 (i7-1370P 6P+8E AVX-VNNI + 96-EU Iris Xe):
            # ORT MLAS AVX-VNNI INT8 fits 23 MB MiniLM inside 24 MB L3 cache at 123.2 chunks/s vs
            # 32.2 chunks/s on OpenVINO dynamic-shape GPU FP16 (3.8x faster on CPU!).
            # Therefore `auto` prefers CPU AVX-VNNI INT8 when available; use `--iris-xe` to explicitly
            # offload ingestion off CPU cores onto the Intel iGPU.
            if self._hw.get("has_avx_vnni"):
                return False
            return bool(self._hw.get("intel_render_rw")) or (
                platform.system() == "Windows" and bool(self._hw.get("intel_igpu_detected"))
            )
        return False

    def _uses_openvino_gpu(self) -> bool:
        return self._active_provider == "OpenVINOExecutionProvider" and ("GPU" in self._active_device.upper())

    def default_batch_size(self) -> int:
        if self._explicit_batch_size is not None:
            return self._explicit_batch_size
        if self._uses_openvino_gpu():
            return 64  # Saturates 96-EU Intel Iris Xe with minimal dispatch overhead
        return 32  # Measured peak on both Skylake AVX2 and Raptor Lake AVX-VNNI (123.2 chunks/s)

    def hardware_info(self) -> dict[str, object]:
        return {
            "accelerator_requested": self.accelerator,
            "active_provider": self._active_provider,
            "active_device": self._active_device,
            "onnx_variant": self.onnx_variant,
            "num_threads": self.num_threads,
            "default_batch_size": self.default_batch_size(),
            "fallback_reason": self._provider_fallback_reason,
            **self._hw,
        }

    def _build_openvino_options(self) -> dict[str, str]:
        self.openvino_cache_dir.mkdir(parents=True, exist_ok=True)
        dev = self.openvino_device or "GPU"
        opts: dict[str, str] = {
            "device_type": dev,
            "cache_dir": str(self.openvino_cache_dir),
            "num_of_threads": str(max(1, self.num_threads)),
        }
        if "GPU" in dev:
            # FP16 doubles Iris Xe EU math throughput and halves unified LPDDR5 bandwidth.
            if dev == "GPU_FP16":
                opts["device_type"] = "GPU"
            opts["precision"] = "FP16"
            # Powered-cooler batch ingestion: disable OpenCL artificial throttling unless user opts in.
            # NOTE: ORT OpenVINO ParseBooleanOption requires exact "True"/"False" (not uppercase "FALSE").
            raw_thr = os.environ.get("KVHAWK_OPENCL_THROTTLE", "False").strip().lower()
            opts["enable_opencl_throttling"] = "True" if raw_thr in ("1", "true", "yes", "on") else "False"
        return opts

    @staticmethod
    def _resolve_from_local_dir(
        local_root: Path, cands: list[str]
    ) -> tuple[Path | None, Path | None, Path | None, str]:
        tok_path: Path | None = None
        onnx_path: Path | None = None
        cfg_path: Path | None = None
        selected_name = "local"
        for cand in cands:
            if (local_root / cand).is_file():
                onnx_path = local_root / cand
                selected_name = cand
                break
        if (local_root / "tokenizer.json").is_file():
            tok_path = local_root / "tokenizer.json"
        elif (local_root / "onnx" / "tokenizer.json").is_file():
            tok_path = local_root / "onnx" / "tokenizer.json"
        if (local_root / "config.json").is_file():
            cfg_path = local_root / "config.json"
        elif (local_root / "onnx" / "config.json").is_file():
            cfg_path = local_root / "onnx" / "config.json"
        return tok_path, onnx_path, cfg_path, selected_name

    def _resolve_model_files(self, prefer_fp16_gpu: bool) -> tuple[Path, Path, Path | None, str]:
        local_root = Path(self.model_id).expanduser()
        tok_path: Path | None = None
        onnx_path: Path | None = None
        cfg_path: Path | None = None
        selected_name = "local"
        cands = _select_onnx_candidates(prefer_fp16_gpu=prefer_fp16_gpu, model_id=self.model_id)

        if local_root.is_dir():
            tok_path, onnx_path, cfg_path, selected_name = self._resolve_from_local_dir(local_root, cands)
        elif _is_explicit_local_path(self.model_id):
            raise FileNotFoundError(f"Local ONNX model directory not found: {local_root}")
        else:
            cached_dir = _local_model_cache_dir(self.model_id, prefer_fp16_gpu=prefer_fp16_gpu)
            if cached_dir is not None:
                tok_path, onnx_path, cfg_path, selected_name = self._resolve_from_local_dir(cached_dir, cands)
            else:
                from huggingface_hub import hf_hub_download

                local_only = _is_offline_env()
                for tok_cand in ("tokenizer.json", "onnx/tokenizer.json"):
                    try:
                        p = Path(hf_hub_download(self.model_id, tok_cand, local_files_only=local_only))
                        if p.is_file():
                            tok_path = p
                            break
                    except Exception:
                        continue
                for cfg_cand in ("config.json", "onnx/config.json"):
                    try:
                        p = Path(hf_hub_download(self.model_id, cfg_cand, local_files_only=local_only))
                        if p.is_file():
                            cfg_path = p
                            break
                    except Exception:
                        continue
                for cand in cands:
                    try:
                        onnx_path = Path(hf_hub_download(self.model_id, cand, local_files_only=local_only))
                        selected_name = cand
                        break
                    except Exception:
                        continue

        if tok_path is None or not tok_path.is_file():
            raise FileNotFoundError(f"Could not resolve tokenizer.json for ONNX model {self.model_id!r}")
        if onnx_path is None or not onnx_path.is_file():
            raise FileNotFoundError(f"Could not resolve ONNX model weights for {self.model_id!r}")
        return tok_path, onnx_path, cfg_path, selected_name

    def _maybe_quantize_cpu_onnx(self, onnx_path: Path, selected_name: str) -> tuple[Path, str]:
        if selected_name.endswith("model.onnx"):
            cache_qdir = _safe_cache_dir("KVHAWK_ONNX_CACHE", "kvhawk_onnx_int8")
            cache_qdir.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", self.model_id)
            q_out = cache_qdir / f"{safe_name}_quint8.onnx"
            if not q_out.is_file():
                try:
                    from onnxruntime.quantization import QuantType, quantize_dynamic

                    quantize_dynamic(str(onnx_path), str(q_out), weight_type=QuantType.QUInt8)
                except Exception:
                    q_out = onnx_path
            if q_out.is_file() and q_out != onnx_path:
                return q_out, f"{selected_name}->dynamic_quint8"
        return onnx_path, selected_name

    def ensure_loaded(self):
        """Lazily initialize ONNX Runtime session + Rust tokenizer without torch or transformers."""
        if self.is_hash_test or self._sess is not None:
            return
        with self._lock:
            if self._sess is not None:
                return
            import onnxruntime as ort
            from tokenizers import Tokenizer as _Tokenizer_chk  # noqa: F401

            avail_eps = set(ort.get_available_providers())
            want_ov = self._wants_openvino_gpu(avail_eps)
            want_ov_gpu = want_ov and ("GPU" in self.openvino_device.upper())
            want_coreml = (self.accelerator == "coreml" or self.use_coreml) and ("CoreMLExecutionProvider" in avail_eps)

            tok_path, onnx_path, cfg_path, selected_name = self._resolve_model_files(prefer_fp16_gpu=want_ov_gpu)

            if cfg_path is not None and cfg_path.is_file():
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if isinstance(cfg.get("hidden_size"), int):
                        self.base_vector_dim = int(cfg["hidden_size"])
                        if self._requested_dim is None:
                            self.vector_dim = self.base_vector_dim
                except Exception:
                    pass

            tok = _load_hf_tokenizer(tok_path, self.max_tokens)

            def _make_session_options(for_openvino: bool) -> ort.SessionOptions:
                so = ort.SessionOptions()
                # OpenVINO EP runs its own graph fusion/FP16 passes; ORT_DISABLE_ALL avoids double-mutating
                # fused subgraphs before OpenVINO sees them, while CPU EP wants ORT_ENABLE_ALL.
                so.graph_optimization_level = (
                    ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                    if for_openvino
                    else ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                )
                so.intra_op_num_threads = max(1, self.num_threads)
                so.inter_op_num_threads = 1
                if not for_openvino:
                    try:
                        so.add_session_config_entry("session.intra_op.allow_spinning", "1")
                    except Exception:
                        pass
                return so

            sess = None
            if want_ov:
                try:
                    ov_opts = self._build_openvino_options()
                    cand_sess = ort.InferenceSession(
                        str(onnx_path),
                        sess_options=_make_session_options(for_openvino=True),
                        providers=[("OpenVINOExecutionProvider", ov_opts), "CPUExecutionProvider"],
                    )
                    # CRITICAL: ORT silently falls back to CPUExecutionProvider without raising when OpenVINO
                    # cannot open the requested device (e.g., missing intel-compute-runtime / LevelZero driver).
                    # Never leave the session on unquantized FP32 + ORT_DISABLE_ALL in that case!
                    active_eps = list(cand_sess.get_providers()) if hasattr(cand_sess, "get_providers") else ["OpenVINOExecutionProvider"]
                    if "OpenVINOExecutionProvider" in active_eps:
                        sess = cand_sess
                        self._active_provider = "OpenVINOExecutionProvider"
                        self._active_device = ov_opts.get("device_type", self.openvino_device)
                        if ov_opts.get("precision"):
                            selected_name = f"{selected_name}->ov_{self._active_device.lower()}_{ov_opts['precision'].lower()}"
                        else:
                            selected_name = f"{selected_name}->ov_{self._active_device.lower()}"
                    else:
                        self._provider_fallback_reason = (
                            f"OpenVINOExecutionProvider did not bind device={ov_opts.get('device_type')} "
                            f"(active_providers={active_eps}; check intel-compute-runtime / level-zero driver); "
                            f"fell back to CPU INT8"
                        )
                        del cand_sess
                        sess = None
                except Exception as exc:
                    self._provider_fallback_reason = f"OpenVINOExecutionProvider failed ({exc}); fell back to CPU"
                    sess = None

            if sess is None and want_coreml:
                onnx_path, selected_name = self._maybe_quantize_cpu_onnx(onnx_path, selected_name)
                try:
                    cand_sess = ort.InferenceSession(
                        str(onnx_path),
                        sess_options=_make_session_options(for_openvino=False),
                        providers=["CoreMLExecutionProvider", "CPUExecutionProvider"],
                    )
                    active_eps = list(cand_sess.get_providers()) if hasattr(cand_sess, "get_providers") else ["CoreMLExecutionProvider"]
                    if "CoreMLExecutionProvider" in active_eps:
                        sess = cand_sess
                        self._active_provider = "CoreMLExecutionProvider"
                        self._active_device = "ANE/GPU"
                    else:
                        self._provider_fallback_reason = (
                            f"CoreMLExecutionProvider did not bind (active_providers={active_eps}); fell back to CPU"
                        )
                        del cand_sess
                        sess = None
                except Exception as exc:
                    self._provider_fallback_reason = f"CoreMLExecutionProvider failed ({exc}); fell back to CPU"
                    sess = None

            if sess is None:
                # If we initially fetched FP16/FP32 for OpenVINO GPU and fell back to CPU, re-resolve x86 INT8 artifact.
                if want_ov_gpu:
                    try:
                        tok_path, onnx_path, _cfg2, selected_name = self._resolve_model_files(prefer_fp16_gpu=False)
                    except Exception:
                        pass
                onnx_path, selected_name = self._maybe_quantize_cpu_onnx(onnx_path, selected_name)
                sess = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=_make_session_options(for_openvino=False),
                    providers=["CPUExecutionProvider"],
                )
                self._active_provider = "CPUExecutionProvider"
                self._active_device = "CPU_AVX_VNNI" if self._hw.get("has_avx_vnni") else "CPU"

            self._tok = tok
            self._sess = sess
            self._input_names = {inp.name for inp in sess.get_inputs()}
            outs = sess.get_outputs()
            if outs and len(outs[0].shape) >= 2 and isinstance(outs[0].shape[-1], int):
                self.base_vector_dim = int(outs[0].shape[-1])
                if self._requested_dim is not None:
                    if self._requested_dim > self.base_vector_dim:
                        raise ValueError(
                            f"Requested dim={self._requested_dim} exceeds ONNX output dim={self.base_vector_dim}"
                        )
                    self.vector_dim = self._requested_dim
                else:
                    self.vector_dim = self.base_vector_dim
            self.onnx_variant = selected_name
            sel_low = selected_name.lower()
            onnx_fname_low = onnx_path.name.lower()
            if "quint8" in sel_low or "qint8" in sel_low or "int8" in sel_low:
                self.quant_dtype = QUANT_DTYPE_INT8
            elif "fp16" in onnx_fname_low or "fp16" in sel_low:
                self.quant_dtype = "fp16"

    def try_ensure_loaded(self, timeout_s: float = 4.0) -> bool:
        """Attempt `ensure_loaded()` within `timeout_s`; return False on offline/timeout/load failure."""
        if self.is_hash_test or self._sess is not None:
            return True
        try:
            local_ready = has_local_onnx_model(self.model_id)
        except Exception:
            local_ready = False
        if _is_offline_env() and not local_ready:
            return False
        if local_ready:
            try:
                self.ensure_loaded()
                return self._sess is not None
            except Exception:
                return False

        err_box: list[BaseException] = []

        def _worker() -> None:
            try:
                self.ensure_loaded()
            except BaseException as exc:
                err_box.append(exc)

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        th.join(timeout=max(0.05, float(timeout_s)))
        if th.is_alive() or err_box or self._sess is None:
            return False
        return True

    def _hash_encode(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.vector_dim), dtype=np.float32)
        for ri, txt in enumerate(texts):
            words = re.findall(r"[a-z0-9_]{2,}", txt.lower())
            grams = list(words)
            for w in words:
                if len(w) >= 4:
                    grams.extend(w[j : j + 3] for j in range(len(w) - 2))
            for g in grams:
                h = zlib.crc32(g.encode("utf-8"))
                idx = h % self.vector_dim
                sign = 1.0 if ((h >> 16) & 1) else -1.0
                mat[ri, idx] += sign
            norm = float(np.linalg.norm(mat[ri]))
            if norm > 0.0:
                mat[ri] /= norm
        return mat

    def encode_texts(
        self,
        texts: list[str],
        is_query: bool = False,
        batch_size: int | None = None,
        dim: int | None = None,
    ) -> np.ndarray:
        if dim is not None:
            req_dim = int(dim)
            if req_dim <= 0:
                raise ValueError(f"Unsupported embedding dim={req_dim}; expected positive integer")
            if self.matryoshka_dims and req_dim not in self.matryoshka_dims:
                raise ValueError(
                    f"Unsupported Matryoshka dim={req_dim} for {self.model_id!r}; expected one of {self.matryoshka_dims}"
                )
        if not texts:
            return np.zeros((0, int(dim) if dim is not None else self.vector_dim), dtype=np.float32)
        if self.is_hash_test:
            raw_hash = self._hash_encode(texts)
            target_dim = int(dim) if dim is not None else self.vector_dim
            if target_dim < raw_hash.shape[1]:
                return slice_mrl(raw_hash, dim=target_dim)
            return raw_hash

        self.ensure_loaded()
        assert self._tok is not None and self._sess is not None
        target_dim = int(dim) if dim is not None else self.vector_dim
        if target_dim <= 0:
            raise ValueError(f"Unsupported embedding dim={target_dim}; expected positive integer")
        if target_dim > self.base_vector_dim:
            raise ValueError(f"Requested dim={target_dim} exceeds model base dim={self.base_vector_dim}")

        eff_bs = int(batch_size) if (batch_size is not None and int(batch_size) > 0) else self.default_batch_size()

        low_id = self.model_id.lower()
        if self.input_format == "goal_first":
            if is_query:
                texts = [format_goal_first_query(t) for t in texts]
            else:
                texts = [format_goal_first_premise(t) for t in texts]
        elif is_query and ("bge" in low_id or "arctic" in low_id):
            texts = [f"Represent this sentence for searching relevant passages: {sanitize_embed_text(t)}" for t in texts]
        else:
            texts = [sanitize_embed_text(t) for t in texts]

        # Stream Rust tokenization + length-sorting in bounded outer windows (`2048` texts) so large
        # 50k-150k chunk builds never hold 100k+ Rust Encoding objects in RAM simultaneously.
        n = len(texts)
        out_mat = np.empty((n, target_dim), dtype=np.float32)
        if hasattr(self._tok, "no_padding"):
            self._tok.no_padding()
        pad_id = self._tok.token_to_id("[PAD]")
        pad_val = int(pad_id) if pad_id is not None else 0
        ov_gpu = self._uses_openvino_gpu()
        bucket_seq = ov_gpu or (self._active_provider == "CoreMLExecutionProvider")
        outer_win = max(eff_bs * 32, 2048)

        for w0 in range(0, n, outer_win):
            w_texts = texts[w0 : w0 + outer_win]
            raw_encs = self._tok.encode_batch(w_texts)
            wn = len(raw_encs)
            order = sorted(range(wn), key=lambda i: len(raw_encs[i].ids)) if wn > eff_bs else list(range(wn))

            for s0 in range(0, wn, eff_bs):
                b_idx = order[s0 : s0 + eff_bs]
                b_encs = [raw_encs[i] for i in b_idx]
                max_l = max(1, max(len(e.ids) for e in b_encs))
                if bucket_seq:
                    for bkt in (32, 64, 128, 256, 512):
                        if max_l <= bkt:
                            max_l = min(self.max_tokens, bkt)
                            break
                real_bs = len(b_encs)
                run_bs = real_bs
                if ov_gpu and real_bs < eff_bs:
                    # Pad partial tail batch to a tiny static set (1, 8, 32, eff_bs) so OpenVINO GPU never
                    # triggers an expensive OpenCL/LevelZero recompile on arbitrary tail batch sizes.
                    for b_bkt in (1, 8, 32, eff_bs):
                        if real_bs <= b_bkt:
                            run_bs = b_bkt
                            break

                ids = np.full((run_bs, max_l), pad_val, dtype=np.int64)
                mask = np.zeros((run_bs, max_l), dtype=np.int64)
                tids = np.zeros((run_bs, max_l), dtype=np.int64) if "token_type_ids" in self._input_names else None
                for r_i, enc in enumerate(b_encs):
                    ln = len(enc.ids)
                    if ln:
                        ids[r_i, :ln] = enc.ids
                        mask[r_i, :ln] = enc.attention_mask
                        if tids is not None and getattr(enc, "type_ids", None):
                            tids[r_i, :ln] = enc.type_ids
                feed = {"input_ids": ids, "attention_mask": mask}
                if tids is not None:
                    feed["token_type_ids"] = tids

                hidden = self._sess.run(None, feed)[0][:real_bs]  # (real_bs, L, D) or (real_bs, D)
                real_mask = mask[:real_bs]
                if hidden.ndim == 2:
                    pooled = hidden.astype(np.float32, copy=False)
                elif self.pooling_mode == "cls":
                    pooled = hidden[:, 0, :].astype(np.float32, copy=False)
                else:
                    m_f = real_mask[:, :, None].astype(np.float32)
                    denom = np.maximum(m_f.sum(axis=1), 1e-6)
                    pooled = (hidden.astype(np.float32, copy=False) * m_f).sum(axis=1) / denom

                if target_dim < pooled.shape[1]:
                    pooled = pooled[:, :target_dim]
                norms = np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
                pooled = (pooled / norms).astype(np.float32, copy=False)
                for r_i, local_i in enumerate(b_idx):
                    out_mat[w0 + local_i] = pooled[r_i]

        return out_mat

    @staticmethod
    def quantize_int8(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if vecs.shape[0] == 0:
            return np.zeros((0, vecs.shape[1]), dtype=np.int8), np.zeros((0,), dtype=np.float16)
        max_abs = np.maximum(np.max(np.abs(vecs), axis=1), 1e-6)
        sc = (max_abs / 127.0).astype(np.float16)
        i8 = np.clip(np.round(vecs / sc.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
        return i8, sc

    def encode_int8(
        self,
        texts: list[str],
        is_query: bool = False,
        batch_size: int | None = None,
        dim: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        vecs = self.encode_texts(texts, is_query=is_query, batch_size=batch_size, dim=dim)
        return self.quantize_int8(vecs)


OnnxDenseEmbedder = OnnxInt8Embedder


class CpuDenseInt8Store:
    """Stores read-only mmap'd base INT8 vectors alongside mutable overlay/patch INT8 vectors."""

    def __init__(self, embedder: OnnxInt8Embedder):
        self.embedder = embedder
        self.dim = int(embedder.vector_dim)
        # Base mmap arrays (read-only zero-copy!)
        self.base_bids = np.zeros((0,), dtype=np.int64)
        self.base_i8: np.ndarray = np.zeros((0, self.dim), dtype=np.int8)
        self.base_sc: np.ndarray = np.zeros((0,), dtype=np.float16)
        # Dynamic overlay / layer / patch rows
        self.ov_bids: list[int] = []
        self.ov_bid_to_row: dict[int, int] = {}
        self.ov_i8 = np.zeros((0, self.dim), dtype=np.int8)
        self.ov_sc = np.zeros((0,), dtype=np.float16)

    def clear(self):
        self.base_bids = np.zeros((0,), dtype=np.int64)
        self.base_i8 = np.zeros((0, self.dim), dtype=np.int8)
        self.base_sc = np.zeros((0,), dtype=np.float16)
        self.ov_bids.clear()
        self.ov_bid_to_row.clear()
        self.ov_i8 = np.zeros((0, self.dim), dtype=np.int8)
        self.ov_sc = np.zeros((0,), dtype=np.float16)

    def attach_mmap(self, base_bids: np.ndarray, base_i8: np.ndarray, base_sc: np.ndarray):
        self.base_bids = base_bids
        self.base_i8 = base_i8
        self.base_sc = base_sc
        if base_i8.ndim == 2 and base_i8.shape[1] != self.dim:
            self.dim = int(base_i8.shape[1])
            self.embedder.vector_dim = self.dim
            self.ov_i8 = np.zeros((0, self.dim), dtype=np.int8)

    def remove_bids(self, bids: Iterable[int]):
        drop = {int(b) for b in bids if int(b) in self.ov_bid_to_row}
        if not drop:
            return
        keep_rows = [i for i, b in enumerate(self.ov_bids) if b not in drop]
        self.ov_bids = [self.ov_bids[i] for i in keep_rows]
        self.ov_bid_to_row = {b: idx for idx, b in enumerate(self.ov_bids)}
        if keep_rows:
            self.ov_i8 = self.ov_i8[keep_rows]
            self.ov_sc = self.ov_sc[keep_rows]
        else:
            self.ov_i8 = np.zeros((0, self.dim), dtype=np.int8)
            self.ov_sc = np.zeros((0,), dtype=np.float16)

    def add_vectors(self, bids: list[int], i8: np.ndarray, sc: np.ndarray, is_base: bool = False):
        if not bids:
            return
        if is_base and len(self.base_bids) == 0:
            self.dim = int(i8.shape[1])
            self.base_bids = np.asarray(bids, dtype=np.int64)
            self.base_i8 = np.ascontiguousarray(i8, dtype=np.int8)
            self.base_sc = np.ascontiguousarray(sc, dtype=np.float16)
            return
        self.remove_bids(bids)
        if i8.shape[1] != self.dim:
            self.dim = int(i8.shape[1])
        start_idx = len(self.ov_bids)
        for off, bid in enumerate(bids):
            self.ov_bid_to_row[int(bid)] = start_idx + off
            self.ov_bids.append(int(bid))
        if self.ov_i8.shape[0] == 0:
            self.ov_i8 = np.ascontiguousarray(i8, dtype=np.int8)
            self.ov_sc = np.ascontiguousarray(sc, dtype=np.float16)
        else:
            self.ov_i8 = np.concatenate([self.ov_i8, i8], axis=0)
            self.ov_sc = np.concatenate([self.ov_sc, sc], axis=0)

    def add_texts(self, bids: list[int], texts: list[str], is_base: bool = False):
        if not bids:
            return
        i8, sc = self.embedder.encode_int8(texts, is_query=False)
        self.add_vectors(bids, i8, sc, is_base=is_base)

    def _score_matrix(
        self,
        qv: np.ndarray,
        bids_arr: np.ndarray | list[int],
        i8_mat: np.ndarray,
        sc_arr: np.ndarray,
        tombstones: set[int],
        allowed_bids: set[int] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = int(i8_mat.shape[0])
        if n == 0:
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        sims = np.empty((n,), dtype=np.float32)
        chunk = 4096
        for s0 in range(0, n, chunk):
            e0 = min(n, s0 + chunk)
            sims[s0:e0] = (i8_mat[s0:e0].astype(np.float32) @ qv) * sc_arr[s0:e0].astype(np.float32)
        bids_np = np.asarray(bids_arr, dtype=np.int64)
        for i, bid in enumerate(bids_np.tolist()):
            if bid in tombstones or (allowed_bids is not None and bid not in allowed_bids):
                sims[i] = -1e9
        return sims, bids_np

    def score(
        self,
        query: str,
        tombstones: set[int],
        top_k: int = 64,
        allowed_bids: set[int] | None = None,
    ) -> list[tuple[float, int]]:
        if len(self.base_bids) == 0 and len(self.ov_bids) == 0:
            return []
        qv = self.embedder.encode_texts([query], is_query=True)[0]
        all_sims: list[np.ndarray] = []
        all_bids: list[np.ndarray] = []
        if len(self.base_bids) > 0:
            s_b, b_b = self._score_matrix(qv, self.base_bids, self.base_i8, self.base_sc, tombstones, allowed_bids)
            all_sims.append(s_b)
            all_bids.append(b_b)
        if len(self.ov_bids) > 0:
            s_o, b_o = self._score_matrix(qv, self.ov_bids, self.ov_i8, self.ov_sc, tombstones, allowed_bids)
            all_sims.append(s_o)
            all_bids.append(b_o)
        sims = all_sims[0] if len(all_sims) == 1 else np.concatenate(all_sims)
        bids = all_bids[0] if len(all_bids) == 1 else np.concatenate(all_bids)
        if sims.size == 0:
            return []
        k = min(max(1, int(top_k)), int(sims.size))
        idx = np.argpartition(sims, -k)[-k:]
        out = [(float(sims[i]), int(bids[i])) for i in idx if sims[i] > -1e8]
        out.sort(key=lambda x: x[0], reverse=True)
        return out


class OnnxCrossEncoderReranker:
    """Zero-PyTorch INT8 ONNX cross-encoder reranker (Stage-2 top-N -> top-K) with offline graceful fallback."""

    def __init__(
        self,
        model_id: str | bool | None = DEFAULT_RERANKER_MODEL,
        max_tokens: int | None = None,
        num_threads: int | None = None,
    ):
        spec = resolve_reranker_model_spec(model_id, max_tokens)
        if spec is None:
            self.model_id = ""
            self.max_tokens = DEFAULT_RERANKER_MAX_TOKENS
            self.disabled_reason: str | None = "disabled"
        else:
            self.model_id, resolved_max = spec
            self.max_tokens = max(32, int(resolved_max))
            self.disabled_reason = None
        self.is_hash_test = self.model_id in ("hash_reranker_test", "bge_m3_hash_test")
        self.is_strong_code_reranker = any(tag in self.model_id.lower() for tag in _STRONG_CODE_RERANKER_TAGS)
        self._hw = detect_intel_hardware()
        if num_threads is not None:
            self.num_threads = int(num_threads)
        elif self._hw.get("is_intel_hybrid") and int(self._hw.get("p_cores_physical", 0)) > 0:
            # Small-batch cross-encoder matrices stall on mixed P/E-core thread barriers; pin to P-cores.
            self.num_threads = int(self._hw["p_cores_physical"])
        else:
            self.num_threads = min(6, _recommended_cpu_threads(self._hw))
        self.onnx_variant = self.model_id if self.is_hash_test else "unloaded"
        self._lock = threading.Lock()
        self._tok = None
        self._sess = None
        self._input_names: set[str] = set()
        self._torch_tok = None
        self._torch_model = None
        self._torch_device: str | None = None

    @property
    def is_available(self) -> bool:
        return self.disabled_reason is None and bool(self.model_id)

    def _resolve_files(self) -> tuple[Path, Path, str]:
        local_root = Path(self.model_id)
        cands = _select_onnx_candidates(prefer_fp16_gpu=False)
        tok_path: Path | None = None
        onnx_path: Path | None = None
        selected = "local"

        if local_root.is_dir():
            for cand in cands:
                if (local_root / cand).is_file():
                    onnx_path = local_root / cand
                    selected = cand
                    break
            if (local_root / "tokenizer.json").is_file():
                tok_path = local_root / "tokenizer.json"
        else:
            from huggingface_hub import hf_hub_download

            tok_path = Path(hf_hub_download(self.model_id, "tokenizer.json"))
            for cand in cands:
                try:
                    onnx_path = Path(hf_hub_download(self.model_id, cand))
                    selected = cand
                    break
                except Exception:
                    continue

        if tok_path is None or not tok_path.is_file():
            raise FileNotFoundError(f"Could not resolve tokenizer.json for reranker {self.model_id!r}")
        if onnx_path is None or not onnx_path.is_file():
            raise FileNotFoundError(f"Could not resolve ONNX weights for reranker {self.model_id!r}")
        return tok_path, onnx_path, selected

    def _try_load_torch_backend(self) -> bool:
        """Optional lazy-imported PyTorch FP16/CUDA cross-encoder fallback (ONLY for PyTorch-only repos like BAAI/bge-reranker-v2-m3)."""
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            use_cuda = torch.cuda.is_available()
            dev = "cuda" if use_cuda else "cpu"
            dtype = torch.float16 if use_cuda else torch.float32
            tok = AutoTokenizer.from_pretrained(self.model_id)
            try:
                mdl = AutoModelForSequenceClassification.from_pretrained(self.model_id, dtype=dtype)
            except TypeError:
                mdl = AutoModelForSequenceClassification.from_pretrained(self.model_id, torch_dtype=dtype)
            mdl.to(dev)
            mdl.eval()
            self._torch_tok = tok
            self._torch_model = mdl
            self._torch_device = dev
            self.onnx_variant = f"torch_{'cuda_fp16' if use_cuda else 'cpu_fp32'}"
            return True
        except Exception:
            return False

    def ensure_loaded(self) -> bool:
        if not self.is_available:
            return False
        if self.is_hash_test or self._sess is not None or self._torch_model is not None:
            return True
        with self._lock:
            if not self.is_available:
                return False
            if self._sess is not None or self._torch_model is not None:
                return True
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer as _Tokenizer_chk  # noqa: F401

                tok_path, onnx_path, selected = self._resolve_files()
                if selected.endswith("model.onnx"):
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
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail_eps else ["CPUExecutionProvider"]
                sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
                self._tok = tok
                self._sess = sess
                self._input_names = {inp.name for inp in sess.get_inputs()}
                active_ep = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
                self.onnx_variant = f"{selected}@{active_ep}" if active_ep != "CPUExecutionProvider" else selected
                return True
            except Exception as exc:
                # Only attempt lazy PyTorch fallback for explicit HF strong-code rerankers (e.g. BAAI/bge-reranker-v2-m3);
                # never import torch for missing local paths or standard ONNX CPU rerankers!
                if self.is_strong_code_reranker and not Path(self.model_id).is_absolute() and self._try_load_torch_backend():
                    return True
                self.disabled_reason = f"unavailable: {exc}"
                return False

    def _hash_score_pairs(self, query: str, passages: list[str]) -> np.ndarray:
        q_toks = set(re.findall(r"[a-z0-9_]{2,}", query.lower()))
        scores = np.zeros((len(passages),), dtype=np.float32)
        if not q_toks:
            return scores
        for i, p in enumerate(passages):
            p_low = p.lower()
            p_toks = set(re.findall(r"[a-z0-9_]{2,}", p_low))
            overlap = len(q_toks & p_toks)
            exact_phrase = 2.0 if query.strip().lower() in p_low else 0.0
            if overlap == 0 and exact_phrase == 0.0:
                scores[i] = -6.0
            else:
                scores[i] = float(overlap) / max(1.0, float(len(q_toks))) * 4.0 + exact_phrase - 1.5
        return scores

    def _score_pairs_torch(self, query: str, passages: list[str], batch_size: int) -> np.ndarray:
        import torch

        assert self._torch_tok is not None and self._torch_model is not None and self._torch_device is not None
        char_cap = max(512, self.max_tokens * 5)
        pairs = [(query, p[:char_cap]) for p in passages]
        n = len(pairs)
        out = np.empty((n,), dtype=np.float32)
        bs = max(1, int(batch_size))
        with torch.no_grad():
            for s0 in range(0, n, bs):
                b_pairs = pairs[s0 : s0 + bs]
                enc = self._torch_tok(
                    b_pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_tokens,
                    return_tensors="pt",
                )
                enc = {k: v.to(self._torch_device) for k, v in enc.items()}
                logits = self._torch_model(**enc).logits.float().detach().cpu().numpy()
                if logits.ndim == 2 and logits.shape[1] == 1:
                    sc = logits[:, 0]
                elif logits.ndim == 2 and logits.shape[1] >= 2:
                    sc = logits[:, 1] - logits[:, 0]
                else:
                    sc = logits.reshape(-1)
                out[s0 : s0 + len(b_pairs)] = sc
        return out

    def score_pairs(self, query: str, passages: list[str], batch_size: int = 24) -> np.ndarray | None:
        if not passages:
            return np.zeros((0,), dtype=np.float32)
        if not self.is_available:
            return None
        if self.is_hash_test:
            return self._hash_score_pairs(query, passages)
        if not self.ensure_loaded():
            return None
        if self._torch_model is not None:
            return self._score_pairs_torch(query, passages, batch_size=batch_size)
        assert self._tok is not None and self._sess is not None

        bs = max(1, int(batch_size))
        n = len(passages)
        out = np.empty((n,), dtype=np.float32)
        pad_id = self._tok.token_to_id("[PAD]")
        pad_val = int(pad_id) if pad_id is not None else 0
        # Trim very long passages before Rust tokenization so 24 pairs stay inside ~15-30ms CPU budget.
        char_cap = max(512, self.max_tokens * 5)
        pairs = [(query, p[:char_cap]) for p in passages]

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
            feed = {"input_ids": ids, "attention_mask": mask}
            if tids is not None:
                feed["token_type_ids"] = tids
            logits = np.asarray(self._sess.run(None, feed)[0], dtype=np.float32)
            if logits.ndim == 2 and logits.shape[1] == 1:
                sc = logits[:, 0]
            elif logits.ndim == 2 and logits.shape[1] >= 2:
                sc = logits[:, 1] - logits[:, 0]
            else:
                sc = logits.reshape(-1)
            out[s0 : s0 + cur_bs] = sc
        return out
