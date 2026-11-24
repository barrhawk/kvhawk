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

from .ast_chunker import HAS_TREE_SITTER, AstChunk, chunk_file_ast
from .firewall import IgnoreFirewall, InlineSecretScanner
from .images import KVIMAGE_SCHEMA, KVImageStore
from .json_grammar import JsonSelectorGrammar
from .layers import KVLAYER_SCHEMA, LayerRecord
from .onnx_embedder import DEFAULT_ONNX_MODEL, ONNX_MODEL_PRESETS, OnnxInt8Embedder
from .symbol_graph import SymbolGraphIndex
from .tlb import NumpyTokenTLB
from .workspace import KVHawkWorkspace

__version__ = "0.2.0"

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
    "JsonSelectorGrammar",
    "KVLAYER_SCHEMA",
    "LayerRecord",
    "KVHawkWorkspace",
    "NumpyTokenTLB",
    "IgnoreFirewall",
    "InlineSecretScanner",
    "OnnxInt8Embedder",
    "DEFAULT_ONNX_MODEL",
    "ONNX_MODEL_PRESETS",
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
