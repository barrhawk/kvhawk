"""KVHawk v2.0 Native Reactive World-State Model Substrate (`kvhawk.world_state`).

STRICT ZERO_TORCH_OK:
  Eagerly imports ONLY `paged_runtime` and `seed_generator` (pure stdlib + NumPy).
  PyTorch modules (`gated_attention`, `dr_grpo_physcost`, `colab_tpu_prep`) are
  lazily imported on attribute access via PEP 562 `__getattr__`.
"""

from __future__ import annotations

import importlib
from typing import Any

from kvhawk.world_state.paged_runtime import (
    DEFAULT_MANIFEST_DOMAINS,
    DEFAULT_SCONV_KERNEL_SIZE,
    DEFAULT_SCONV_TAIL_STATES,
    DIRECTORY_CARTRIDGE_TOKENS,
    FIVE_HOP_SCALE_TOKENS,
    GLOBAL3_LEAF_TOKENS,
    MAX_ACTIVE_WHISKERS,
    MAX_SPECULATIVE_BRANCHES,
    PINNED_REGISTER_TOKENS,
    POINTER_BRANCHING_FACTOR,
    REPREFILL_SLA_MS,
    SHADOW_TOKEN_BUFFER_BYTES,
    TWO_HOP_1B_L2_RAM_MIB,
    TWO_HOP_SCALE_TOKENS,
    ZONE0_OS_TOKENS,
    ZONE1_DOMAIN_TOKENS,
    BranchDescriptor,
    CompactionReceipt,
    HotSwapReceipt,
    InterruptReceipt,
    KVHawkPagedRuntime,
    KVMarkProvenanceError,
    LoopedPageKey,
    PhysicalKVPage,
    PointerNavigationResult,
    PointerNode,
    PreemptibleDualChannelRouter,
    RePrefillSLABreachError,
    System1PointerTree,
    TickHeartbeatReceipt,
    WhiskerCommitReceipt,
    WhiskerDropReceipt,
    WhiskerPool,
    WhiskerSlot,
)
from kvhawk.world_state.seed_generator import (
    PHASE0_DOMAINS,
    PHASE0_STRATA,
    generate_stratified_phase0_dataset,
)
from kvhawk.world_state.intra_agentic_env import (
    STREAM_PROPORTIONS,
    ChessTacticTask,
    CodeBranchTask,
    CoWEpisodeReceipt,
    DeploymentTick,
    Diablo2ReflexTask,
    IntraAgenticSandbox,
    StreamHarnessResult,
    WhiskerVoiceTask,
    abort_speculative_branch,
    build_chess_task_suite,
    build_code_task_suite,
    build_diablo2_task_suite,
    build_whisker_voice_suite,
    generate_deployment_stream,
    is_legal_chess_move_geometry,
    parse_primary_opcode,
    score_deployment_tick_output,
    verify_chess_candidate,
    verify_python_candidate,
)
from kvhawk.world_state.staged_curriculum import (
    CurriculumEpisode,
    CurriculumStage,
    StagedInductionCurriculum,
    default_staged_curriculum_stages,
)
from kvhawk.world_state.mvcc_ipc_runtime import (
    CanaryMaskViolationError,
    ComaGrpoAdvantage,
    ExplorerBranch,
    ImmutableTrunk,
    KVMarkCommit,
    KVMarkVerificationError,
    MountedSplice,
    MultiAgentMVCCRuntime,
    MVCCBranchError,
    SavepointRecord,
    TargetBudgetHingeReward,
    TrunkPage,
    apply_rope,
)
from kvhawk.world_state.v211_benchmarks import (
    SuiteABlindQueryGenerator,
    SuiteAShard,
    SuiteATask,
    SuiteBMvccDebugGenerator,
    SuiteBTask,
    kv_ram_bytes_3bit,
    kv_ram_bytes_bf16,
    operating_point_a1_budget,
    operating_point_a2_comparison,
)

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # Lazy submodules
    "gated_attention": ("kvhawk.world_state.gated_attention", None),
    "dr_grpo_physcost": ("kvhawk.world_state.dr_grpo_physcost", None),
    "colab_tpu_prep": ("kvhawk.world_state.colab_tpu_prep", None),
    "whisker_zero_model": ("kvhawk.world_state.whisker_zero_model", None),
    "inkling_dual_mask": ("kvhawk.world_state.inkling_dual_mask", None),
    # Lazy symbols from inkling_dual_mask (v2.0.8 Dual-Mask Zero-Forgetting)
    "DualMaskBatch": ("kvhawk.world_state.inkling_dual_mask", "DualMaskBatch"),
    "DualMaskTokenClassifier": ("kvhawk.world_state.inkling_dual_mask", "DualMaskTokenClassifier"),
    "ControlMaskedQOLoRA": ("kvhawk.world_state.inkling_dual_mask", "ControlMaskedQOLoRA"),
    "SeamIsolatedShortConv": ("kvhawk.world_state.inkling_dual_mask", "SeamIsolatedShortConv"),
    "LeafPostConvKVLoRA": ("kvhawk.world_state.inkling_dual_mask", "LeafPostConvKVLoRA"),
    "LMinus8UncertaintyGate": ("kvhawk.world_state.inkling_dual_mask", "LMinus8UncertaintyGate"),
    "SyntheticInkling2Config": ("kvhawk.world_state.inkling_dual_mask", "SyntheticInkling2Config"),
    "SyntheticInkling2Layer": ("kvhawk.world_state.inkling_dual_mask", "SyntheticInkling2Layer"),
    "SyntheticInkling2LoopedModel": ("kvhawk.world_state.inkling_dual_mask", "SyntheticInkling2LoopedModel"),
    "freeze_inkling2_dualmask_trunk": ("kvhawk.world_state.inkling_dual_mask", "freeze_inkling2_dualmask_trunk"),
    "verify_inkling2_dualmask_invariants": ("kvhawk.world_state.inkling_dual_mask", "verify_inkling2_dualmask_invariants"),
    # Lazy symbols from whisker_zero_model
    "WhiskerZeroConfig": ("kvhawk.world_state.whisker_zero_model", "WhiskerZeroConfig"),
    "KVHawkWhiskerZero": ("kvhawk.world_state.whisker_zero_model", "KVHawkWhiskerZero"),
    "WhiskerZeroTokenizer": ("kvhawk.world_state.whisker_zero_model", "WhiskerZeroTokenizer"),
    "WhiskerKVCache": ("kvhawk.world_state.whisker_zero_model", "WhiskerKVCache"),
    "WhiskerSlot": ("kvhawk.world_state.whisker_zero_model", "WhiskerSlot"),
    "ste_quantize_kv": ("kvhawk.world_state.whisker_zero_model", "ste_quantize_kv"),
    # Lazy symbols from gated_attention
    "ExecMode": ("kvhawk.world_state.gated_attention", "ExecMode"),
    "RMSNorm": ("kvhawk.world_state.gated_attention", "RMSNorm"),
    "LoRALinear": ("kvhawk.world_state.gated_attention", "LoRALinear"),
    "CartridgeHop2Adapter": ("kvhawk.world_state.gated_attention", "CartridgeHop2Adapter"),
    "AttentionKVCache": ("kvhawk.world_state.gated_attention", "AttentionKVCache"),
    "KVHawkGatedAttention": ("kvhawk.world_state.gated_attention", "KVHawkGatedAttention"),
    "LMinus8DualInterruptProbe": ("kvhawk.world_state.gated_attention", "LMinus8DualInterruptProbe"),
    "E2B_GLOBAL_KV_LAYERS": ("kvhawk.world_state.gated_attention", "E2B_GLOBAL_KV_LAYERS"),
    "E2B_NUM_KV_SHARED_LAYERS": ("kvhawk.world_state.gated_attention", "E2B_NUM_KV_SHARED_LAYERS"),
    "GEMMA26B_GLOBAL_KV_LAYERS": ("kvhawk.world_state.gated_attention", "GEMMA26B_GLOBAL_KV_LAYERS"),
    # Lazy symbols from dr_grpo_physcost
    "PhysCostRewardConfig": ("kvhawk.world_state.dr_grpo_physcost", "PhysCostRewardConfig"),
    "PhysCostContextDrGRPO": ("kvhawk.world_state.dr_grpo_physcost", "PhysCostContextDrGRPO"),
    "chunked_softcapped_log_probs": ("kvhawk.world_state.dr_grpo_physcost", "chunked_softcapped_log_probs"),
    "score_whisker_rollouts": ("kvhawk.world_state.dr_grpo_physcost", "score_whisker_rollouts"),
    # Lazy symbols from colab_tpu_prep
    "patch_colab_tpu_and_blackwell_env": ("kvhawk.world_state.colab_tpu_prep", "patch_colab_tpu_and_blackwell_env"),
    "build_gemma4_26b_a4b_qlora_kwargs": ("kvhawk.world_state.colab_tpu_prep", "build_gemma4_26b_a4b_qlora_kwargs"),
    "TileAligned128Collator": ("kvhawk.world_state.colab_tpu_prep", "TileAligned128Collator"),
    "TILE_BUCKETS_128": ("kvhawk.world_state.colab_tpu_prep", "TILE_BUCKETS_128"),
    "TPU_BATCH_MULTIPLE": ("kvhawk.world_state.colab_tpu_prep", "TPU_BATCH_MULTIPLE"),
    "GEMMA4_EOS_TOKEN_IDS": ("kvhawk.world_state.colab_tpu_prep", "GEMMA4_EOS_TOKEN_IDS"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_path, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_path)
        val = mod if attr is None else getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + list(_LAZY_EXPORTS.keys()))


__all__ = [
    # Eager ZERO_TORCH_OK runtime & seed generator exports
    "DEFAULT_MANIFEST_DOMAINS",
    "DEFAULT_SCONV_KERNEL_SIZE",
    "DEFAULT_SCONV_TAIL_STATES",
    "DIRECTORY_CARTRIDGE_TOKENS",
    "FIVE_HOP_SCALE_TOKENS",
    "GLOBAL3_LEAF_TOKENS",
    "MAX_ACTIVE_WHISKERS",
    "MAX_SPECULATIVE_BRANCHES",
    "PHASE0_DOMAINS",
    "PHASE0_STRATA",
    "PINNED_REGISTER_TOKENS",
    "POINTER_BRANCHING_FACTOR",
    "REPREFILL_SLA_MS",
    "SHADOW_TOKEN_BUFFER_BYTES",
    "TWO_HOP_1B_L2_RAM_MIB",
    "TWO_HOP_SCALE_TOKENS",
    "ZONE0_OS_TOKENS",
    "ZONE1_DOMAIN_TOKENS",
    "BranchDescriptor",
    "CompactionReceipt",
    "HotSwapReceipt",
    "InterruptReceipt",
    "KVHawkPagedRuntime",
    "KVMarkProvenanceError",
    "LoopedPageKey",
    "PhysicalKVPage",
    "PointerNavigationResult",
    "PointerNode",
    "PreemptibleDualChannelRouter",
    "RePrefillSLABreachError",
    "System1PointerTree",
    "TickHeartbeatReceipt",
    "WhiskerCommitReceipt",
    "WhiskerDropReceipt",
    "WhiskerPool",
    "WhiskerSlot",
    "CurriculumEpisode",
    "CurriculumStage",
    "StagedInductionCurriculum",
    "default_staged_curriculum_stages",
    "generate_stratified_phase0_dataset",
    "STREAM_PROPORTIONS",
    "ChessTacticTask",
    "CodeBranchTask",
    "CoWEpisodeReceipt",
    "DeploymentTick",
    "Diablo2ReflexTask",
    "IntraAgenticSandbox",
    "StreamHarnessResult",
    "WhiskerVoiceTask",
    "abort_speculative_branch",
    "build_chess_task_suite",
    "build_code_task_suite",
    "build_diablo2_task_suite",
    "build_whisker_voice_suite",
    "generate_deployment_stream",
    "is_legal_chess_move_geometry",
    "parse_primary_opcode",
    "score_deployment_tick_output",
    "verify_chess_candidate",
    "verify_python_candidate",
    # v2.1.1 Phase 0 Latent IPC + MVCC exports (ZERO_TORCH_OK)
    "CanaryMaskViolationError",
    "ComaGrpoAdvantage",
    "ExplorerBranch",
    "ImmutableTrunk",
    "KVMarkCommit",
    "KVMarkVerificationError",
    "MountedSplice",
    "MultiAgentMVCCRuntime",
    "MVCCBranchError",
    "SavepointRecord",
    "TargetBudgetHingeReward",
    "TrunkPage",
    "apply_rope",
    "SuiteABlindQueryGenerator",
    "SuiteAShard",
    "SuiteATask",
    "SuiteBMvccDebugGenerator",
    "SuiteBTask",
    "kv_ram_bytes_3bit",
    "kv_ram_bytes_bf16",
    "operating_point_a1_budget",
    "operating_point_a2_comparison",
    # Lazy PyTorch / Colab exports
    *sorted(_LAZY_EXPORTS.keys()),
]
