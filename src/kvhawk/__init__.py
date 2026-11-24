"""KVHawk: OS Virtual Memory for LLMs (Zero-PyTorch CPU/MCP + Fused 3-Bit Triton GPU Engine)."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

# Keep frozen flat intra-module imports intact without editing SHA-256-locked source files.
_PKG_DIR = str(Path(__file__).resolve().parent)
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

from .ann_index import IvfInt8Index
from .ast_chunker import HAS_TREE_SITTER, AstChunk, chunk_file_ast
from .firewall import IgnoreFirewall, InlineSecretScanner
from .images import KVIMAGE_SCHEMA, KVImageStore, OCIRegistryClient, generate_signing_key
from .json_grammar import JsonSelectorGrammar
from .layers import KVLAYER_SCHEMA, LayerRecord
from .local_daemon import UnixSocketKVHawkClient, ensure_local_daemon
from .mmap_store import CacheFileLock, safe_replace
from .onnx_embedder import (
    DEFAULT_ONNX_MAX_TOKENS,
    DEFAULT_ONNX_MODEL,
    DEFAULT_RERANKER_MODEL,
    ONNX_MODEL_PRESETS,
    RERANKER_MODEL_PRESETS,
    OnnxCrossEncoderReranker,
    OnnxInt8Embedder,
)
from .ops import init_mcp_config, pull_onnx_model, run_doctor
from .symbol_graph import SymbolGraphIndex
from .tlb import MultiMmapTLB, NumpyTokenTLB
from .workspace import KVHawkWorkspace

__version__ = "0.3.0"

_LAZY_GPU_EXPORTS = {
    "TurboQuantCodec": ("gemma4_turboquant_paging_pt", "TurboQuantCodec"),
    "TurboQuantGlobalKVCache": ("gemma4_turboquant_paging_pt", "TurboQuantGlobalKVCache"),
    "PreallocTurboQuantKVCache": ("triton_turboquant_attn", "PreallocTurboQuantKVCache"),
    "NativeL14MultiVectorRouter": ("stage2_nope_kv_router", "NativeL14MultiVectorRouter"),
    "TwoLevelIVFRouterIndex": ("stage2_nope_kv_router", "TwoLevelIVFRouterIndex"),
    "NVMeTurboQuantKVStore": ("stage2_nope_kv_router", "NVMeTurboQuantKVStore"),
    "NativeGemmaTokenTLB": ("hawk1b_engine", "NativeGemmaTokenTLB"),
    "TwoLevelIVF1BitIndex": ("hawk1b_engine", "TwoLevelIVF1BitIndex"),
    "FlatNVMeKVShardStore": ("stage25_flat_nvme_kv", "FlatNVMeKVShardStore"),
    "TwoStageCascadeRouter": ("stage25_flat_nvme_kv", "TwoStageCascadeRouter"),
    "DynamicKVRepoOverlay": ("stage25_flat_nvme_kv", "DynamicKVRepoOverlay"),
}

__all__ = [
    "__version__",
    "HAS_TREE_SITTER",
    "AstChunk",
    "chunk_file_ast",
    "SymbolGraphIndex",
    "KVIMAGE_SCHEMA",
    "KVImageStore",
    "OCIRegistryClient",
    "generate_signing_key",
    "CacheFileLock",
    "safe_replace",
    "IvfInt8Index",
    "JsonSelectorGrammar",
    "KVLAYER_SCHEMA",
    "LayerRecord",
    "UnixSocketKVHawkClient",
    "ensure_local_daemon",
    "KVHawkWorkspace",
    "MultiMmapTLB",
    "NumpyTokenTLB",
    "IgnoreFirewall",
    "InlineSecretScanner",
    "OnnxInt8Embedder",
    "DEFAULT_ONNX_MODEL",
    "ONNX_MODEL_PRESETS",
    "run_doctor",
    "pull_onnx_model",
    "init_mcp_config",
    *_LAZY_GPU_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    spec = _LAZY_GPU_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
