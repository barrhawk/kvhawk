"""KVHawk: OS Virtual Memory for LLMs (Fused 3-Bit Triton Attention + Mutable .kvrepo Swap)."""
from __future__ import annotations

import sys
from pathlib import Path

# Keep frozen flat intra-module imports intact without editing SHA-256-locked source files.
_PKG_DIR = str(Path(__file__).resolve().parent)
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

from gemma4_turboquant_paging_pt import TurboQuantCodec, TurboQuantGlobalKVCache
from hawk1b_engine import NativeGemmaTokenTLB, TwoLevelIVF1BitIndex
from stage2_nope_kv_router import NativeL14MultiVectorRouter, NVMeTurboQuantKVStore, TwoLevelIVFRouterIndex
from stage25_flat_nvme_kv import DynamicKVRepoOverlay, FlatNVMeKVShardStore, TwoStageCascadeRouter
from triton_turboquant_attn import PreallocTurboQuantKVCache
from .layers import KVLAYER_SCHEMA, LayerRecord
from .workspace import KVHawkWorkspace

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "KVLAYER_SCHEMA",
    "LayerRecord",
    "KVHawkWorkspace",
    "TurboQuantCodec",
    "TurboQuantGlobalKVCache",
    "PreallocTurboQuantKVCache",
    "NativeL14MultiVectorRouter",
    "TwoLevelIVFRouterIndex",
    "NVMeTurboQuantKVStore",
    "NativeGemmaTokenTLB",
    "TwoLevelIVF1BitIndex",
    "FlatNVMeKVShardStore",
    "TwoStageCascadeRouter",
    "DynamicKVRepoOverlay",
]
