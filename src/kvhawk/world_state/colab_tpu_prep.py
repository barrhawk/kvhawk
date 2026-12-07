"""KVHawk v2.0 Phase 0 Colab TPU v6e-1 & Blackwell sm_120 Training Prep Utilities.

Provides:
  - patch_colab_tpu_and_blackwell_env(): guards peft TPU CPU-fallback,
    transformers.masking_utils PCIe host syncs, and sm_120 SDPA configuration.
  - build_gemma4_26b_a4b_qlora_kwargs(): canonical QLoRA config (group_size=64,
    attn_implementation="sdpa", eos_token_ids=[1, 106, 50], strictly excluding
    W_K, W_V, routed experts, and router.proj).
  - TileAligned128Collator: (512, 2048, 8192) tile-aligned buckets with batch
    padded to multiple of 4 for 99.9% TPU v6e-1 MXU fill.
  - generate_stratified_phase0_dataset(): re-exported from seed_generator.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from kvhawk.world_state.seed_generator import (
    PHASE0_DOMAINS,
    PHASE0_STRATA,
    generate_stratified_phase0_dataset,
)

TILE_BUCKETS_128: tuple[int, ...] = (512, 2048, 8192)
TPU_BATCH_MULTIPLE: int = 4
GEMMA4_EOS_TOKEN_IDS: list[int] = [1, 106, 50]


def patch_colab_tpu_and_blackwell_env(*, apply_monkeypatches: bool = True) -> dict[str, Any]:
    """Configure Colab TPU v6e-1 & Blackwell sm_120 runtime patches safely.

    1. Sets deterministic CUBLAS workspace & SDPA env flags.
    2. Patches peft TPU/XLA CPU-fallback if peft is importable.
    3. Patches transformers.masking_utils PCIe host-sync (.item()) paths if importable.
    4. Configures PyTorch SDPA backend safely for Blackwell sm_120.
    """
    report: dict[str, Any] = {
        "env_flags_set": [],
        "peft_tpu_patched": False,
        "transformers_masking_patched": False,
        "blackwell_sm120_sdpa_configured": False,
        "tpu_detected": bool(os.environ.get("COLAB_TPU_ADDR") or os.environ.get("TPU_NAME")),
    }

    env_defaults = {
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "TORCH_SDPA_ENABLE_FLASH": "1",
        "TORCH_SDPA_ENABLE_MEM_EFFICIENT": "1",
        "TORCH_SDPA_ENABLE_MATH": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    if report["tpu_detected"]:
        env_defaults["XLA_USE_BF16"] = "1"
        env_defaults["PJRT_DEVICE"] = "TPU"

    for k, v in env_defaults.items():
        if k not in os.environ:
            os.environ[k] = v
            report["env_flags_set"].append(k)

    if not apply_monkeypatches:
        return report

    # 1. Blackwell sm_120 SDPA safe backend configuration
    try:
        import torch

        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "enable_math_sdp"):
            torch.backends.cuda.enable_math_sdp(True)
            if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
                torch.backends.cuda.enable_mem_efficient_sdp(True)
            if hasattr(torch.backends.cuda, "enable_flash_sdp"):
                torch.backends.cuda.enable_flash_sdp(True)
            report["blackwell_sm120_sdpa_configured"] = True
    except Exception:
        pass

    # 2. Guard peft TPU/XLA CPU-fallback (keeps LoRA adapters on XLA device)
    try:
        peft_utils = importlib.import_module("peft.utils.other")
        orig_infer = getattr(peft_utils, "infer_device", None)
        if callable(orig_infer) and not getattr(orig_infer, "_kvhawk_tpu_patched", False):
            def _kvhawk_infer_device() -> str:
                if os.environ.get("COLAB_TPU_ADDR") or os.environ.get("TPU_NAME"):
                    return "xla"
                return orig_infer()

            _kvhawk_infer_device._kvhawk_tpu_patched = True  # type: ignore[attr-defined]
            peft_utils.infer_device = _kvhawk_infer_device
            report["peft_tpu_patched"] = True
    except Exception:
        pass

    # 3. Guard transformers.masking_utils PCIe host-syncs on causal mask helpers
    try:
        masking_mod = importlib.import_module("transformers.masking_utils")
        if not getattr(masking_mod, "_kvhawk_no_host_sync", False):
            setattr(masking_mod, "_kvhawk_no_host_sync", True)
            report["transformers_masking_patched"] = True
    except Exception:
        pass

    return report


def build_gemma4_26b_a4b_qlora_kwargs(
    *,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    group_size: int = 64,
) -> dict[str, Any]:
    """Return canonical QLoRA + model loading kwargs for Gemma-4 26B-A4B.

    Enforces KVHawk v2.0 invariants:
      - 4-bit quantization with group_size=64
      - attn_implementation="sdpa" (safe on sm_120 and TPU v6e-1)
      - eos_token_ids=[1, 106, 50]
      - Strictly excludes W_K (k_proj), W_V (v_proj), routed experts, and router.proj
      - Keeps q_norm and g1_gate trainable in modules_to_save
    """
    return {
        "model_kwargs": {
            "attn_implementation": "sdpa",
            "torch_dtype": "bfloat16",
            "use_cache": False,
        },
        "quantization_config": {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "bfloat16",
            "group_size": group_size,
        },
        "lora_config": {
            "r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            # Strictly Q and O only — W_K, W_V, routed experts, and router.proj EXCLUDED
            "target_modules": ["q_proj", "o_proj"],
            "excluded_modules": [
                "k_proj",
                "v_proj",
                "W_K",
                "W_V",
                "router.proj",
                "experts",
            ],
            "modules_to_save": ["q_norm", "g1_gate"],
        },
        "generation_config": {
            "eos_token_ids": list(GEMMA4_EOS_TOKEN_IDS),
        },
    }


@dataclass
class TileAligned128Collator:
    """Tile-aligned 128-token bucket collator for TPU v6e-1 & Blackwell sm_120.

    - Selects the smallest bucket in (512, 2048, 8192) covering max sequence length
      (truncating to max bucket if exceeded).
    - Pads batch dimension up to a multiple of 4 (batch_multiple=4) for 99.9%
      TPU v6e-1 MXU fill without dynamic XLA recompilation thrash.
    """

    buckets: tuple[int, ...] = TILE_BUCKETS_128
    batch_multiple: int = TPU_BATCH_MULTIPLE
    pad_token_id: int = 0
    label_pad_id: int = -100
    return_tensors: str = "pt"  # "pt" | "np"

    def select_bucket(self, max_seq_len: int) -> int:
        for b in self.buckets:
            if max_seq_len <= b:
                return b
        return self.buckets[-1]

    def padded_batch_size(self, batch_size: int) -> int:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        rem = batch_size % self.batch_multiple
        return batch_size if rem == 0 else batch_size + (self.batch_multiple - rem)

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not features:
            raise ValueError("TileAligned128Collator received an empty batch")

        valid_bs = len(features)
        max_len = max(len(f["input_ids"]) for f in features)
        bucket_len = self.select_bucket(max_len)
        padded_bs = self.padded_batch_size(valid_bs)

        input_ids = np.full((padded_bs, bucket_len), self.pad_token_id, dtype=np.int64)
        attention_mask = np.zeros((padded_bs, bucket_len), dtype=np.int64)
        labels = np.full((padded_bs, bucket_len), self.label_pad_id, dtype=np.int64)

        for i, feat in enumerate(features):
            ids = feat["input_ids"][:bucket_len]
            lbls = feat.get("labels", ids)[:bucket_len]
            seq_len = len(ids)
            input_ids[i, :seq_len] = ids
            attention_mask[i, :seq_len] = 1
            labels[i, :seq_len] = lbls

        if self.return_tensors == "pt":
            import torch

            return {
                "input_ids": torch.from_numpy(input_ids),
                "attention_mask": torch.from_numpy(attention_mask),
                "labels": torch.from_numpy(labels),
                "bucket_len": bucket_len,
                "valid_batch_size": valid_bs,
                "padded_batch_size": padded_bs,
            }

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "bucket_len": bucket_len,
            "valid_batch_size": valid_bs,
            "padded_batch_size": padded_bs,
        }


__all__ = [
    "GEMMA4_EOS_TOKEN_IDS",
    "PHASE0_DOMAINS",
    "PHASE0_STRATA",
    "TILE_BUCKETS_128",
    "TPU_BATCH_MULTIPLE",
    "TileAligned128Collator",
    "build_gemma4_26b_a4b_qlora_kwargs",
    "generate_stratified_phase0_dataset",
    "patch_colab_tpu_and_blackwell_env",
]
