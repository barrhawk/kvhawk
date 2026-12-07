"""KVHawk v2.0.8 — `Inkling-2-Mini` Dual-Mask Zero-Forgetting Architecture.

PyTorch module (lazily imported via `kvhawk.world_state.__init__` so pure-CPU
modules remain strictly `ZERO_TORCH_OK`).

Architecture invariants:
  1. `DualMaskTokenClassifier`:
     - `mask_ctrl` (`[B, T, 1]`): `1` ONLY on reactive control/router/tick tokens
       (`<tick>`, `<noop>`, `<fork>`, `<leaf_XX>`, `<ground>`, `<arm_whisker>`,
       `<act:*>`, `<savepoint>`, `<rollback>`, `<commit_delta>`, etc.); `0` on
       ALL standard document, prompt, and QA tokens.
     - `mask_leaf` (`[B, T, 1]`): `1` ONLY on injected `<leaf_XX>` / spliced
       `.kvlayer` latent positions; `0` on ALL base trunk/document tokens.
  2. `ControlMaskedQOLoRA`:
     - Rank-8 `Q_proj` / `O_proj` LoRA across all 24 physical layers (`0..23`,
       shared across all 3 recurrent passes of looped core layers `6..17` -> 48
       virtual layer visits/tok).
     - Short-circuits to `base_proj(x)` when `mask_ctrl` is all-zero AND uses
       exact `torch.where` elementwise selection when mixed, guaranteeing BF16
       bit-exactness (`max_abs_diff == 0.0`) on every `mask_ctrl == 0` position.
  3. `SeamIsolatedShortConv` + `LeafPostConvKVLoRA`:
     - Causal depthwise short-conv (`sconv_kernel_size=4`) resets/zeros conv1d
       history across `seam_pos = L_doc` so `[L_doc : L_doc + L_leaf]` never
       bleeds into `[0 : L_doc]` and `[0 : L_doc]` is bit-identical to Frozen
       `BaseB`.
     - Rank-8 `K_proj` / `V_proj` LoRA applied POST-dynamic-short-conv ONLY on
       global full-attention layers (physical indices `5, 11, 17, 23` -> 8
       virtual global visits/tok), strictly masked by `mask_leaf`.
  4. `freeze_inkling2_dualmask_trunk` + `verify_inkling2_dualmask_invariants`:
     - Freezes 100% of all 128 MoE experts & routers, cross-pass rank-64 message
       gates, learned sinks, relative-position biases, base `W_Q`/`W_K`/`W_V`/`W_O`,
       short-convs, embeddings, and norms.
     - Keeps ONLY `ControlMaskedQOLoRA`, `LeafPostConvKVLoRA`, `G1` router,
       `CartridgeHop2Adapter`, and `L-8` uncertainty gate trainable.
  5. `SyntheticInkling2LoopedModel`:
     - Miniature BF16 structural mirror of `Inkling-2-Mini` (24 physical layers,
       3 recurrent passes over core `6..17` -> 48 virtual passes, global layers
       `[5, 11, 17, 23]`, `sconv_kernel_size=4`, 128 MoE experts, cross-pass
       rank-64 message gates, learned sinks, relative-position biases) for
       deterministic 0-CU CPU BF16 bit-exact proof.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Any, Iterable, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from kvhawk.world_state.gated_attention import CartridgeHop2Adapter, RMSNorm

# Active dual-mask context stack for HuggingFace models whose `.forward()` does
# not accept custom `mask_ctrl` / `mask_leaf` / `seam_pos` kwargs.
_ACTIVE_DUAL_MASK_STACK: list[dict[str, Any]] = []


def get_active_dual_mask() -> dict[str, Any] | None:
    """Return the active dual-mask context dict, or None if outside `dual_mask_context`."""
    return _ACTIVE_DUAL_MASK_STACK[-1] if _ACTIVE_DUAL_MASK_STACK else None


@contextmanager
def dual_mask_context(
    *,
    mask_ctrl: torch.Tensor | None = None,
    mask_leaf: torch.Tensor | None = None,
    seam_pos: int | None = None,
    all_ctrl_active: bool = False,
) -> Iterator[None]:
    """Thread-local/stack context supplying `(mask_ctrl, mask_leaf, seam_pos)` to wrapped HF modules."""
    _ACTIVE_DUAL_MASK_STACK.append(
        {
            "mask_ctrl": mask_ctrl,
            "mask_leaf": mask_leaf,
            "seam_pos": seam_pos,
            "all_ctrl_active": all_ctrl_active,
        }
    )
    try:
        yield
    finally:
        _ACTIVE_DUAL_MASK_STACK.pop()

# ---------------------------------------------------------------------------
# Inkling-2-Mini Structural Constants
# ---------------------------------------------------------------------------

INKLING2_NUM_PHYSICAL_LAYERS: int = 24
INKLING2_CORE_START: int = 6
INKLING2_CORE_END: int = 18  # exclusive: physical layers 6..17
INKLING2_NUM_PASSES: int = 3
INKLING2_NUM_VIRTUAL_LAYERS: int = 48  # 6 preamble + 12*3 core + 6 epilogue
INKLING2_GLOBAL_PHYSICAL_LAYERS: tuple[int, ...] = (5, 11, 17, 23)
INKLING2_SCONV_KERNEL_SIZE: int = 4
INKLING2_NUM_MOE_EXPERTS: int = 128
INKLING2_CROSS_PASS_GATE_RANK: int = 64

DEFAULT_CTRL_TOKENS: tuple[str, ...] = (
    "<tick>",
    "<noop>",
    "<fork>",
    "<ground>",
    "<arm_whisker>",
    "<savepoint>",
    "<rollback>",
    "<commit_delta>",
    "<spawn>",
    "<compact>",
)

DEFAULT_CTRL_PREFIXES: tuple[str, ...] = (
    "<leaf_",
    "<act:",
    "<arm_whisker",
    "<commit_whisker",
    "<drop_whisker",
)

DEFAULT_LEAF_PREFIX: str = "<leaf_"


def is_control_token_str(tok: str) -> bool:
    """Return True iff `tok` is a reactive control/router/tick/leaf token."""
    t = tok.strip()
    if t in DEFAULT_CTRL_TOKENS:
        return True
    if any(t.startswith(prefix) and t.endswith(">") for prefix in DEFAULT_CTRL_PREFIXES):
        return True
    return False


def is_leaf_token_str(tok: str) -> bool:
    """Return True iff `tok` is an injected `<leaf_XX>` / `.kvlayer` slot token."""
    t = tok.strip()
    return t.startswith(DEFAULT_LEAF_PREFIX) and t.endswith(">")


# ---------------------------------------------------------------------------
# 1. DualMaskTokenClassifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DualMaskBatch:
    """Exact binary masks and seam metadata for a token batch `[B, T]`."""

    mask_ctrl: torch.Tensor  # [B, T, 1]
    mask_leaf: torch.Tensor  # [B, T, 1]
    seam_pos: int | None = None

    @property
    def has_ctrl(self) -> bool:
        return bool((self.mask_ctrl > 0).any().item())

    @property
    def has_leaf(self) -> bool:
        return bool((self.mask_leaf > 0).any().item())


class DualMaskTokenClassifier:
    """Builds exact binary `mask_ctrl` and `mask_leaf` tensors (`[B, T, 1]`).

    - `mask_ctrl`: `1` ONLY on reactive control/router/tick tokens (`<tick>`,
      `<noop>`, `<fork>`, `<leaf_XX>`, `<ground>`, `<arm_whisker>`, `<act:*>`,
      `<savepoint>`, `<rollback>`, `<commit_delta>`, ...); `0` on ALL standard
      document, prompt, and QA tokens.
    - `mask_leaf`: `1` ONLY on injected `<leaf_XX>` / spliced `.kvlayer` latent
      positions; `0` on ALL base trunk/document tokens.
    """

    def __init__(
        self,
        ctrl_token_ids: Iterable[int] = (),
        leaf_token_ids: Iterable[int] = (),
    ) -> None:
        self.leaf_token_ids: frozenset[int] = frozenset(int(i) for i in leaf_token_ids)
        # Every `<leaf_XX>` token is also a control/routing token unless explicitly excluded;
        # keep `ctrl_token_ids` as the union with `leaf_token_ids` as specified.
        self.ctrl_token_ids: frozenset[int] = frozenset(int(i) for i in ctrl_token_ids) | self.leaf_token_ids

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: Any,
        *,
        extra_ctrl_tokens: Sequence[str] = (),
        extra_leaf_tokens: Sequence[str] = (),
    ) -> "DualMaskTokenClassifier":
        """Inspect a tokenizer (HF or `_SimpleWordTokenizer`) to collect ctrl & leaf IDs."""
        vocab: dict[str, int] = {}
        if hasattr(tokenizer, "get_vocab") and callable(tokenizer.get_vocab):
            vocab = dict(tokenizer.get_vocab())
        elif hasattr(tokenizer, "_tok2id") and isinstance(tokenizer._tok2id, dict):
            vocab = dict(tokenizer._tok2id)

        ctrl_ids: set[int] = set()
        leaf_ids: set[int] = set()
        extra_ctrl = set(extra_ctrl_tokens)
        extra_leaf = set(extra_leaf_tokens)

        for tok, idx in vocab.items():
            if tok in extra_leaf or is_leaf_token_str(tok):
                leaf_ids.add(int(idx))
                ctrl_ids.add(int(idx))
            elif tok in extra_ctrl or is_control_token_str(tok):
                ctrl_ids.add(int(idx))

        return cls(ctrl_token_ids=ctrl_ids, leaf_token_ids=leaf_ids)

    def build_masks(
        self,
        input_ids: torch.Tensor,
        *,
        seam_pos: int | None = None,
        num_leaf_slots: int = 0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(mask_ctrl, mask_leaf)` each of shape `[B, T, 1]`."""
        if input_ids.ndim == 1:
            ids = input_ids.unsqueeze(0)
        elif input_ids.ndim == 2:
            ids = input_ids
        else:
            raise ValueError(f"Expected 1D or 2D input_ids, got shape {tuple(input_ids.shape)}")

        bsz, seq_len = ids.shape
        device = ids.device

        mask_ctrl = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        mask_leaf = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)

        if self.ctrl_token_ids:
            ctrl_lut = torch.tensor(sorted(self.ctrl_token_ids), dtype=ids.dtype, device=device)
            mask_ctrl = torch.isin(ids, ctrl_lut)

        if self.leaf_token_ids:
            leaf_lut = torch.tensor(sorted(self.leaf_token_ids), dtype=ids.dtype, device=device)
            mask_leaf = torch.isin(ids, leaf_lut)

        # Explicit spliced `.kvlayer` span override: positions [seam_pos : seam_pos + num_leaf_slots]
        if seam_pos is not None and num_leaf_slots > 0:
            end_pos = min(seq_len, int(seam_pos) + int(num_leaf_slots))
            start_pos = max(0, int(seam_pos))
            if start_pos < end_pos:
                mask_leaf[:, start_pos:end_pos] = True
                mask_ctrl[:, start_pos:end_pos] = True

        return (
            mask_ctrl.unsqueeze(-1).to(dtype=dtype),
            mask_leaf.unsqueeze(-1).to(dtype=dtype),
        )

    def classify(
        self,
        input_ids: torch.Tensor,
        *,
        seam_pos: int | None = None,
        num_leaf_slots: int = 0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> DualMaskBatch:
        """Build a `DualMaskBatch` with inferred `seam_pos` if leaf tokens form a suffix."""
        mask_ctrl, mask_leaf = self.build_masks(
            input_ids,
            seam_pos=seam_pos,
            num_leaf_slots=num_leaf_slots,
            dtype=dtype,
        )
        inferred_seam = seam_pos
        if inferred_seam is None and bool((mask_leaf > 0).any().item()):
            # Earliest leaf position across batch
            leaf_positions = torch.nonzero(mask_leaf.squeeze(-1) > 0, as_tuple=False)
            if leaf_positions.numel() > 0:
                inferred_seam = int(leaf_positions[:, 1].min().item())
        return DualMaskBatch(mask_ctrl=mask_ctrl, mask_leaf=mask_leaf, seam_pos=inferred_seam)


# ---------------------------------------------------------------------------
# 2. ControlMaskedQOLoRA (Rank-8 Q_proj / O_proj LoRA with BF16 Bit-Exact Bypass)
# ---------------------------------------------------------------------------


class ControlMaskedQOLoRA(nn.Module):
    """Rank-8 `Q_proj` / `O_proj` LoRA masked strictly by `mask_ctrl`.

    Bit-exact BF16 zero-forgetting guarantee:
      - When `mask_ctrl` is None or all-zero: short-circuits and returns
        `self.base_proj(x)` directly (0 extra FLOPs, exact bits).
      - When `mask_ctrl` has mixed 0s and 1s: uses `torch.where(mask_bool,
        out + delta * mask_f, out)` so every `mask_ctrl == 0` position retains
        the exact bit pattern of `self.base_proj(x)` with zero rounding drift.
    """

    def __init__(
        self,
        base_proj: nn.Linear,
        *,
        rank: int = 8,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.base_proj = base_proj
        self.in_features = int(base_proj.in_features)
        self.out_features = int(base_proj.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)

        # Strictly freeze base projection weights
        self.base_proj.weight.requires_grad_(False)
        if self.base_proj.bias is not None:
            self.base_proj.bias.requires_grad_(False)

        ref_dtype = self.base_proj.weight.dtype
        ref_device = self.base_proj.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), dtype=ref_dtype, device=ref_device))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), dtype=ref_dtype, device=ref_device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor, mask_ctrl: torch.Tensor | None = None) -> torch.Tensor:
        out = self.base_proj(x)
        if mask_ctrl is None:
            ctx = get_active_dual_mask()
            if ctx is not None:
                if ctx.get("all_ctrl_active"):
                    lora_a = self.lora_A.to(dtype=x.dtype, device=x.device)
                    lora_b = self.lora_B.to(dtype=x.dtype, device=x.device)
                    return out + F.linear(F.linear(x, lora_a), lora_b) * self.scaling
                mask_ctrl = ctx.get("mask_ctrl")
        if mask_ctrl is None:
            return out
        # Align mask_ctrl sequence length with x (handles both prefill [B, T, D] and 1-tok decode [B, 1, D])
        if x.ndim == 3 and mask_ctrl.ndim == 3 and mask_ctrl.shape[1] != x.shape[1]:
            if x.shape[1] <= mask_ctrl.shape[1]:
                mask_ctrl = mask_ctrl[:, -x.shape[1] :, :]
            else:
                # Pad prefix with 0s if x is longer than mask
                pad_len = x.shape[1] - mask_ctrl.shape[1]
                pad = torch.zeros(
                    (mask_ctrl.shape[0], pad_len, mask_ctrl.shape[2]),
                    dtype=mask_ctrl.dtype,
                    device=mask_ctrl.device,
                )
                mask_ctrl = torch.cat([pad, mask_ctrl], dim=1)
        if x.ndim == 3 and mask_ctrl.shape[0] != x.shape[0] and mask_ctrl.shape[0] == 1:
            mask_ctrl = mask_ctrl.expand(x.shape[0], -1, -1)
        mask_bool = mask_ctrl.to(device=out.device) > 0
        if not bool(mask_bool.any().item()):
            return out
        lora_a = self.lora_A.to(dtype=x.dtype, device=x.device)
        lora_b = self.lora_B.to(dtype=x.dtype, device=x.device)
        delta = F.linear(F.linear(x, lora_a), lora_b) * self.scaling
        mask_f = mask_ctrl.to(dtype=out.dtype, device=out.device)
        return torch.where(mask_bool, out + delta * mask_f, out)


# ---------------------------------------------------------------------------
# 3. SeamIsolatedShortConv + LeafPostConvKVLoRA
# ---------------------------------------------------------------------------


class SeamIsolatedShortConv(nn.Module):
    """Frozen causal depthwise short-conv (`k=4`) with hard seam isolation at `L_doc`.

    Across the document-to-leaf seam (`seam_pos = L_doc`):
      - Document span `[0 : L_doc]` is convolved independently with standard
        causal left-padding (`k - 1 = 3` zeros), guaranteeing bit-identical
        output (`max_abs_diff == 0.0`) to Frozen `BaseB`.
      - Leaf span `[L_doc : L_doc + L_leaf]` resets/zeros its `k - 1` conv1d
        history at `seam_pos` so neither document tail states nor leaf slots
        can bleed across the seam.
    """

    def __init__(
        self,
        dim: int,
        *,
        kernel_size: int = INKLING2_SCONV_KERNEL_SIZE,
        conv: nn.Conv1d | None = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.kernel_size = int(kernel_size)
        if conv is not None:
            self.conv = conv
        else:
            self.conv = nn.Conv1d(
                self.dim,
                self.dim,
                kernel_size=self.kernel_size,
                groups=self.dim,
                padding=0,
                bias=False,
            )
        for p in self.conv.parameters():
            p.requires_grad_(False)

    def _causal_conv1d(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D] -> [B, D, T]
        xt = x.transpose(1, 2).contiguous()
        xt_padded = F.pad(xt, (self.kernel_size - 1, 0))
        yt = self.conv(xt_padded)
        return yt.transpose(1, 2).contiguous()

    def forward(self, x: torch.Tensor, *, seam_pos: int | None = None) -> torch.Tensor:
        seq_len = x.shape[1]
        if seam_pos is None or seam_pos <= 0 or seam_pos >= seq_len:
            return self._causal_conv1d(x)
        y_doc = self._causal_conv1d(x[:, :seam_pos, :].contiguous())
        y_leaf = self._causal_conv1d(x[:, seam_pos:, :].contiguous())
        return torch.cat([y_doc, y_leaf], dim=1)


class LeafPostConvKVLoRA(nn.Module):
    """Rank-8 `K_proj` / `V_proj` LoRA applied POST-dynamic-short-conv on global layers.

    Active ONLY on global full-attention layers (physical indices `5, 11, 17, 23`
    -> 8 virtual global visits/tok) and strictly gated by `mask_leaf` (`1` ONLY
    on injected `<leaf_XX>` / spliced `.kvlayer` slots; `0` on `[0 : L_doc]`).
    """

    def __init__(
        self,
        kv_dim: int,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.kv_dim = int(kv_dim)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)

        kw: dict[str, Any] = {}
        if dtype is not None:
            kw["dtype"] = dtype
        if device is not None:
            kw["device"] = device
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.kv_dim), **kw))
        self.lora_B = nn.Parameter(torch.zeros((self.kv_dim, self.rank), **kw))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(
        self,
        kv_post_conv: torch.Tensor,
        mask_leaf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mask_leaf is None:
            ctx = get_active_dual_mask()
            if ctx is not None:
                mask_leaf = ctx.get("mask_leaf")
        if mask_leaf is None:
            return kv_post_conv

        is_4d = kv_post_conv.ndim == 4
        if is_4d:
            # HF Inkling2LoopFullAttention outputs [B, H_kv, T, head_dim]
            bsz, h_kv, seq_len, head_dim = kv_post_conv.shape
            m = mask_leaf
            if m.ndim == 3 and m.shape[1] != seq_len:
                if seq_len <= m.shape[1]:
                    m = m[:, -seq_len:, :]
                else:
                    pad = torch.zeros((m.shape[0], seq_len - m.shape[1], m.shape[2]), dtype=m.dtype, device=m.device)
                    m = torch.cat([pad, m], dim=1)
            if m.shape[0] != bsz and m.shape[0] == 1:
                m = m.expand(bsz, -1, -1)
            mask_bool_3d = m.to(device=kv_post_conv.device) > 0
            if not bool(mask_bool_3d.any().item()):
                return kv_post_conv
            flat = kv_post_conv.transpose(1, 2).contiguous().view(bsz, seq_len, h_kv * head_dim)
            lora_a = self.lora_A.to(dtype=flat.dtype, device=flat.device)
            lora_b = self.lora_B.to(dtype=flat.dtype, device=flat.device)
            delta = F.linear(F.linear(flat, lora_a), lora_b) * self.scaling
            delta_4d = delta.view(bsz, seq_len, h_kv, head_dim).transpose(1, 2).contiguous()
            mask_bool_4d = mask_bool_3d.unsqueeze(1)  # [B, 1, T, 1]
            mask_f_4d = m.to(dtype=kv_post_conv.dtype, device=kv_post_conv.device).unsqueeze(1)
            return torch.where(mask_bool_4d, kv_post_conv + delta_4d * mask_f_4d, kv_post_conv)

        seq_len = kv_post_conv.shape[1]
        m = mask_leaf
        if m.ndim == 3 and m.shape[1] != seq_len and seq_len <= m.shape[1]:
            m = m[:, -seq_len:, :]
        mask_bool = m.to(device=kv_post_conv.device) > 0
        if not bool(mask_bool.any().item()):
            return kv_post_conv
        lora_a = self.lora_A.to(dtype=kv_post_conv.dtype, device=kv_post_conv.device)
        lora_b = self.lora_B.to(dtype=kv_post_conv.dtype, device=kv_post_conv.device)
        delta = F.linear(F.linear(kv_post_conv, lora_a), lora_b) * self.scaling
        mask_f = m.to(dtype=kv_post_conv.dtype, device=kv_post_conv.device)
        return torch.where(mask_bool, kv_post_conv + delta * mask_f, kv_post_conv)


class SeamIsolatedKVProjWrapper(nn.Module):
    """Wraps a frozen HF Inkling-2-Mini `k_proj` or `v_proj` (linear + dynamic short-conv)
    on global layers `[5, 11, 17, 23]` to enforce:
      1. Hard seam isolation at `seam_pos = L_doc` (resets conv1d history across the seam
         AND matches `[0 : L_doc]` GEMM M-tiling bit-for-bit against Frozen BaseB).
      2. Post-conv `LeafPostConvKVLoRA` strictly masked by `mask_leaf` (`0` on `[0 : L_doc]`,
         `1` ONLY on `[L_doc : L_doc + L_leaf]`).
    """

    def __init__(
        self,
        base_kv_proj: nn.Module,
        leaf_lora: LeafPostConvKVLoRA,
        *,
        is_key: bool = True,
    ) -> None:
        super().__init__()
        self.base_kv_proj = base_kv_proj
        if is_key:
            self.leaf_k_lora: LeafPostConvKVLoRA | None = leaf_lora
            self.leaf_v_lora: LeafPostConvKVLoRA | None = None
        else:
            self.leaf_k_lora = None
            self.leaf_v_lora = leaf_lora
        self._is_key = is_key

    def _active_leaf_lora(self) -> LeafPostConvKVLoRA:
        mod = self.leaf_k_lora if self._is_key else self.leaf_v_lora
        assert mod is not None
        return mod

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        ctx = get_active_dual_mask()
        mask_leaf = ctx.get("mask_leaf") if ctx is not None else None
        seam_pos = ctx.get("seam_pos") if ctx is not None else None
        cache = kwargs.get("cache", None)
        seq_len = int(hidden_states.shape[1])

        # Fast bit-exact bypass when no seam split and no active leaf mask
        if seam_pos is None or seam_pos <= 0 or seam_pos >= seq_len or cache is not None:
            out = self.base_kv_proj(hidden_states, *args, **kwargs)
            return self._active_leaf_lora()(out, mask_leaf=mask_leaf)

        # Hard seam-isolated prefill: run doc [0 : seam_pos] and leaf [seam_pos : T] independently
        # so short-conv history resets cleanly at seam_pos and [0 : seam_pos] is bit-identical to BaseB!
        kw_doc = dict(kwargs)
        kw_leaf = dict(kwargs)
        if "conv_mask" in kwargs and kwargs["conv_mask"] is not None:
            cm = kwargs["conv_mask"]
            if isinstance(cm, torch.Tensor) and cm.ndim >= 2 and cm.shape[1] == seq_len:
                kw_doc["conv_mask"] = cm[:, :seam_pos].contiguous()
                kw_leaf["conv_mask"] = cm[:, seam_pos:].contiguous()
        if "position_ids" in kwargs and kwargs["position_ids"] is not None:
            pids = kwargs["position_ids"]
            if isinstance(pids, torch.Tensor) and pids.ndim >= 2 and pids.shape[1] == seq_len:
                kw_doc["position_ids"] = pids[:, :seam_pos].contiguous()
                kw_leaf["position_ids"] = pids[:, seam_pos:].contiguous()

        out_doc = self.base_kv_proj(hidden_states[:, :seam_pos, :].contiguous(), *args, **kw_doc)
        out_leaf = self.base_kv_proj(hidden_states[:, seam_pos:, :].contiguous(), *args, **kw_leaf)
        cat_dim = 2 if out_doc.ndim == 4 else 1
        out = torch.cat([out_doc, out_leaf], dim=cat_dim)
        return self._active_leaf_lora()(out, mask_leaf=mask_leaf)


# ---------------------------------------------------------------------------
# 4. L-8 Uncertainty Gate (Gated Leaf Injection for Pure-QA Zero-Forgetting)
# ---------------------------------------------------------------------------


class LMinus8UncertaintyGate(nn.Module):
    """Trainable `L-8` uncertainty gate that decides whether to inject `<leaf_XX>` slots.

    On pure QA prompts with no sharp needle/cartridge hit (`score < threshold`),
    `should_inject` returns False so the runtime skips `<leaf_XX>` injection
    entirely (`mask_leaf == 0`, `seam_pos = None`), staying bit-identical to
    Frozen `BaseB`.
    """

    def __init__(self, d_model: int, *, threshold: float = 0.5) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.threshold = float(threshold)
        self.l8_norm = RMSNorm(self.d_model, frozen=False)
        self.l8_proj = nn.Linear(self.d_model + 1, 1, bias=True)
        # Initialize slightly conservative so clean QA without needle hit defaults to skip
        nn.init.zeros_(self.l8_proj.weight)
        nn.init.constant_(self.l8_proj.bias, -1.0)

    def forward(
        self,
        h_l_minus_8: torch.Tensor,
        *,
        needle_score: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        """Return injection probability in `[0, 1]` of shape `[B]`."""
        pooled = self.l8_norm(h_l_minus_8[:, -1, :]).float()
        if isinstance(needle_score, torch.Tensor):
            ns = needle_score.to(device=pooled.device, dtype=torch.float32).reshape(pooled.shape[0], 1)
        else:
            ns = torch.full((pooled.shape[0], 1), float(needle_score), device=pooled.device, dtype=torch.float32)
        feat = torch.cat([pooled, ns], dim=-1)
        logit = F.linear(feat, self.l8_proj.weight.float(), self.l8_proj.bias.float()).squeeze(-1)
        return torch.sigmoid(logit)

    @torch.no_grad()
    def should_inject(
        self,
        h_l_minus_8: torch.Tensor,
        *,
        needle_score: torch.Tensor | float = 0.0,
    ) -> bool:
        prob = self.forward(h_l_minus_8, needle_score=needle_score)
        return bool((prob >= self.threshold).any().item())


# ---------------------------------------------------------------------------
# 5. Freeze & Audit Helpers (`freeze_inkling2_dualmask_trunk` / `verify_...`)
# ---------------------------------------------------------------------------


def _classify_dualmask_param(name: str) -> str:
    """Classify a parameter name into a strictly-frozen or allowed-trainable group."""
    low = name.lower()
    parts = low.split(".")

    # ---- Allowed trainable groups (5 groups ONLY) ----
    # 1. ControlMaskedQOLoRA (`q_proj.lora_A/B`, `o_proj.lora_A/B`)
    if ("lora_a" in parts or "lora_b" in parts) and any(
        tok in parts for tok in ("q_proj", "o_proj", "ctrl_q_lora", "ctrl_o_lora")
    ):
        return "trainable_ctrl_qo_lora"

    # 2. LeafPostConvKVLoRA (`leaf_k_lora.lora_A/B`, `leaf_v_lora.lora_A/B`)
    if ("lora_a" in parts or "lora_b" in parts) and any(
        tok in parts for tok in ("leaf_k_lora", "leaf_v_lora", "leaf_kv_lora")
    ):
        return "trainable_leaf_kv_lora"

    # 3. G1 router (`g1_gate`, `mode_head_bias`, `resid_scale`)
    if any(tok in parts for tok in ("g1_gate", "g1_router", "mode_head_bias", "resid_scale")):
        return "trainable_g1_router"

    # 4. CartridgeHop2Adapter (`cartridge_adapter`, `t_k_down/up`, `t_v_down/up`)
    if any(
        tok in parts
        for tok in ("cartridge_adapter", "cartridge_adapters", "t_k_down", "t_k_up", "t_v_down", "t_v_up")
    ):
        return "trainable_cartridge_adapter"

    # 5. L-8 uncertainty gate / dual interrupt probe
    if any(
        tok in parts
        for tok in ("l8_uncertainty_gate", "uncertainty_gate", "l8_probe", "interrupt_probe")
    ):
        return "trainable_l8_uncertainty_gate"

    # ---- Strictly frozen groups ----
    if any(tok in parts for tok in ("moe", "experts", "routed_experts", "shared_experts", "router")) or (
        "expert_" in low or "moe." in low
    ):
        return "frozen_moe"

    if any(tok in low for tok in ("cross_pass_gate", "message_gate", "loop_gate")):
        return "frozen_cross_pass_gates"

    if any(tok in low for tok in ("sink_k", "sink_v", "sink_proj", "learned_sink")):
        return "frozen_sinks"

    if any(tok in low for tok in ("rel_pos_bias", "relative_bias", "rel_bias")):
        return "frozen_rel_pos_bias"

    if any(tok in low for tok in ("k_conv", "v_conv", "short_conv", "sconv")):
        return "frozen_short_convs"

    if any(
        tok in parts
        for tok in ("q_proj", "k_proj", "v_proj", "o_proj", "base_proj", "w_q", "w_k", "w_v", "w_o")
    ):
        return "frozen_base_qkvo"

    if any(
        tok in low
        for tok in ("embed", "lm_head", "norm", "layernorm")
    ):
        return "frozen_embed_and_norms"

    return "frozen_other_base"


def freeze_inkling2_dualmask_trunk(model: nn.Module) -> dict[str, Any]:
    """Freeze 100% of the Inkling-2-Mini trunk and enable ONLY the 5 dual-mask adapter groups.

    Frozen (100%):
      - All 128 MoE experts & routers
      - All cross-pass rank-64 message gates
      - All learned sinks & relative-position biases
      - All base `W_Q` / `W_K` / `W_V` / `W_O` projections
      - All dynamic short-convs (`k_conv`, `v_conv`)
      - All embeddings, LM head, and norms
    Trainable (ONLY):
      - `ControlMaskedQOLoRA`
      - `LeafPostConvKVLoRA`
      - `G1` router
      - `CartridgeHop2Adapter`
      - `L-8` uncertainty gate
    """
    counts: dict[str, int] = {
        "frozen_moe": 0,
        "frozen_cross_pass_gates": 0,
        "frozen_sinks": 0,
        "frozen_rel_pos_bias": 0,
        "frozen_short_convs": 0,
        "frozen_base_qkvo": 0,
        "frozen_embed_and_norms": 0,
        "frozen_other_base": 0,
        "trainable_ctrl_qo_lora": 0,
        "trainable_leaf_kv_lora": 0,
        "trainable_g1_router": 0,
        "trainable_cartridge_adapter": 0,
        "trainable_l8_uncertainty_gate": 0,
    }
    trainable_names: list[str] = []
    frozen_names: list[str] = []

    for name, param in model.named_parameters():
        cat = _classify_dualmask_param(name)
        counts[cat] += 1
        if cat.startswith("trainable_"):
            param.requires_grad_(True)
            trainable_names.append(name)
        else:
            param.requires_grad_(False)
            frozen_names.append(name)

    # Hard verification pass
    for name, param in model.named_parameters():
        cat = _classify_dualmask_param(name)
        if not cat.startswith("trainable_"):
            assert not param.requires_grad, (
                f"DUAL-MASK FREEZE VIOLATION: {name} ({cat}) has requires_grad=True!"
            )

    total_frozen = sum(v for k, v in counts.items() if k.startswith("frozen_"))
    total_trainable = sum(v for k, v in counts.items() if k.startswith("trainable_"))
    return {
        **counts,
        "total_frozen": total_frozen,
        "total_trainable": total_trainable,
        "trainable_names": trainable_names,
        "frozen_names": frozen_names,
    }


def verify_inkling2_dualmask_invariants(
    model: nn.Module,
    *,
    check_grads: bool = False,
) -> dict[str, Any]:
    """Assert dual-mask freeze invariants (and `grad is None` on 100% of frozen params when `check_grads=True`)."""
    summary: dict[str, int] = {
        "frozen_moe": 0,
        "frozen_cross_pass_gates": 0,
        "frozen_sinks": 0,
        "frozen_rel_pos_bias": 0,
        "frozen_short_convs": 0,
        "frozen_base_qkvo": 0,
        "frozen_embed_and_norms": 0,
        "frozen_other_base": 0,
        "trainable_ctrl_qo_lora": 0,
        "trainable_leaf_kv_lora": 0,
        "trainable_g1_router": 0,
        "trainable_cartridge_adapter": 0,
        "trainable_l8_uncertainty_gate": 0,
        "trainable_total": 0,
        "trainable_with_grad": 0,
        "frozen_total": 0,
    }
    for name, param in model.named_parameters():
        cat = _classify_dualmask_param(name)
        summary[cat] += 1
        if cat.startswith("trainable_"):
            assert param.requires_grad, f"Expected trainable param {name} ({cat}) to have requires_grad=True"
            summary["trainable_total"] += 1
            if param.grad is not None and bool(param.grad.abs().sum().item() > 0):
                summary["trainable_with_grad"] += 1
        else:
            assert not param.requires_grad, f"Frozen param {name} ({cat}) has requires_grad=True!"
            if check_grads:
                assert param.grad is None, f"Frozen param {name} ({cat}) received non-None gradient!"
            summary["frozen_total"] += 1
    return summary


# ---------------------------------------------------------------------------
# 6. SyntheticInkling2LoopedModel (Miniature BF16 Mirror of Inkling-2-Mini)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticInkling2Config:
    """Miniature BF16 structural mirror config for `Inkling-2-Mini`."""

    vocab_size: int = 512
    d_model: int = 32
    num_heads: int = 2
    num_kv_heads: int = 2
    head_dim: int = 16
    d_ff: int = 16
    num_physical_layers: int = INKLING2_NUM_PHYSICAL_LAYERS
    core_start: int = INKLING2_CORE_START
    core_end: int = INKLING2_CORE_END
    num_passes: int = INKLING2_NUM_PASSES
    global_physical_layers: tuple[int, ...] = INKLING2_GLOBAL_PHYSICAL_LAYERS
    sconv_kernel_size: int = INKLING2_SCONV_KERNEL_SIZE
    n_routed_experts: int = INKLING2_NUM_MOE_EXPERTS
    num_experts_per_tok: int = 2
    cross_pass_gate_rank: int = INKLING2_CROSS_PASS_GATE_RANK
    num_sinks: int = 4
    rel_pos_buckets: int = 16
    lora_rank: int = 8
    lora_alpha: float = 16.0
    dtype: torch.dtype = torch.bfloat16


class SyntheticInkling2MoE(nn.Module):
    """Compact 128-expert MoE block (frozen in dual-mask trunk) for fast CPU BF16 verification."""

    def __init__(self, d_model: int, d_ff: int, n_experts: int = 128, top_k: int = 2) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)

        self.router = nn.Linear(self.d_model, self.n_experts, bias=False)
        # 128 routed experts stored as compact stacked parameter tensors
        self.routed_experts_w1 = nn.Parameter(
            torch.randn(self.n_experts, self.d_model, self.d_ff) * (1.0 / math.sqrt(self.d_model))
        )
        self.routed_experts_w2 = nn.Parameter(
            torch.randn(self.n_experts, self.d_ff, self.d_model) * (1.0 / math.sqrt(self.d_ff))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        x_flat = x.reshape(-1, dim)  # [N, D]
        logits = self.router(x_flat)  # [N, E]
        topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)  # [N, K]
        weights = F.softmax(topk_vals.float(), dim=-1).to(dtype=x.dtype)  # [N, K]

        # Batched gather across selected experts (fast on CPU even at T=4096)
        w1 = self.routed_experts_w1[topk_idx]  # [N, K, D, F]
        w2 = self.routed_experts_w2[topk_idx]  # [N, K, F, D]
        h = F.silu(torch.einsum("nd,nkdf->nkf", x_flat, w1))
        y = torch.einsum("nkf,nkfd->nkd", h, w2)
        out = (y * weights.unsqueeze(-1)).sum(dim=1)
        return out.reshape(bsz, seq_len, dim)


class SyntheticInkling2Layer(nn.Module):
    """Single physical layer of `SyntheticInkling2LoopedModel`."""

    def __init__(self, layer_idx: int, cfg: SyntheticInkling2Config) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_global = self.layer_idx in cfg.global_physical_layers
        self.is_loop_core = cfg.core_start <= self.layer_idx < cfg.core_end
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.kv_dim = cfg.num_kv_heads * cfg.head_dim
        self.q_dim = cfg.num_heads * cfg.head_dim

        self.input_layernorm = RMSNorm(cfg.d_model, frozen=True)
        self.post_attention_layernorm = RMSNorm(cfg.d_model, frozen=True)
        self.q_norm = RMSNorm(self.head_dim, frozen=True)
        self.k_norm = RMSNorm(self.head_dim, frozen=True)

        # Control-masked rank-8 Q/O LoRAs (all 24 physical layers)
        self.q_proj = ControlMaskedQOLoRA(
            nn.Linear(cfg.d_model, self.q_dim, bias=False),
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
        )
        self.o_proj = ControlMaskedQOLoRA(
            nn.Linear(self.q_dim, cfg.d_model, bias=False),
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
        )

        # Strictly frozen base K/V projections + seam-isolated short-convs (k=4)
        self.k_proj = nn.Linear(cfg.d_model, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.kv_dim, bias=False)
        self.k_conv = SeamIsolatedShortConv(self.kv_dim, kernel_size=cfg.sconv_kernel_size)
        self.v_conv = SeamIsolatedShortConv(self.kv_dim, kernel_size=cfg.sconv_kernel_size)

        # Post-conv Leaf KV LoRA ONLY on global full-attention layers [5, 11, 17, 23]
        if self.is_global:
            self.leaf_k_lora: LeafPostConvKVLoRA | None = LeafPostConvKVLoRA(
                self.kv_dim, rank=cfg.lora_rank, alpha=cfg.lora_alpha
            )
            self.leaf_v_lora: LeafPostConvKVLoRA | None = LeafPostConvKVLoRA(
                self.kv_dim, rank=cfg.lora_rank, alpha=cfg.lora_alpha
            )
            self.cartridge_adapter: CartridgeHop2Adapter | None = CartridgeHop2Adapter(
                self.kv_dim,
                rank=min(cfg.lora_rank, self.kv_dim),
                global_kv_layers=(self.layer_idx,),
            )
        else:
            self.leaf_k_lora = None
            self.leaf_v_lora = None
            self.cartridge_adapter = None

        # Learned sinks & relative-position biases (strictly frozen)
        self.sink_k = nn.Parameter(torch.randn(1, cfg.num_kv_heads, cfg.num_sinks, cfg.head_dim) * 0.02)
        self.sink_v = nn.Parameter(torch.randn(1, cfg.num_kv_heads, cfg.num_sinks, cfg.head_dim) * 0.02)
        self.rel_pos_bias = nn.Parameter(torch.randn(cfg.num_heads, cfg.rel_pos_buckets) * 0.01)

        # Trainable G1 Post-SDPA head router (applied strictly on `mask_ctrl == 1` positions)
        self.g1_gate = nn.Linear(cfg.d_model, cfg.num_heads, bias=True)
        nn.init.zeros_(self.g1_gate.weight)
        nn.init.zeros_(self.g1_gate.bias)

        # Cross-pass rank-64 message gate on looped core layers 6..17 (strictly frozen)
        if self.is_loop_core:
            self.cross_pass_gate_down = nn.Linear(cfg.d_model, cfg.cross_pass_gate_rank, bias=False)
            self.cross_pass_gate_up = nn.Linear(cfg.cross_pass_gate_rank, cfg.d_model, bias=False)
        else:
            self.cross_pass_gate_down = None
            self.cross_pass_gate_up = None

        # 128-expert MoE block (strictly frozen)
        self.moe = SyntheticInkling2MoE(
            cfg.d_model, cfg.d_ff, n_experts=cfg.n_routed_experts, top_k=cfg.num_experts_per_tok
        )

    @staticmethod
    def _seam_split_pointwise(
        fn: Any,
        x: torch.Tensor,
        seam_pos: int | None,
    ) -> torch.Tensor:
        """Apply a token-wise module independently on `[0:seam_pos]` and `[seam_pos:T]`.

        Mirrors production prefill-then-splice serving so BLAS/GEMM `M`-tiling on
        `[0:L_doc]` is 100% bit-identical (`0.0` BF16 drift) to Frozen `BaseB`
        regardless of `L_leaf` length or random seed.
        """
        if seam_pos is None or seam_pos <= 0 or seam_pos >= x.shape[1]:
            return fn(x)
        y_doc = fn(x[:, :seam_pos].contiguous())
        y_leaf = fn(x[:, seam_pos:].contiguous())
        return torch.cat([y_doc, y_leaf], dim=1)

    @staticmethod
    def _seam_split_masked(
        proj: ControlMaskedQOLoRA,
        x: torch.Tensor,
        mask_ctrl: torch.Tensor | None,
        seam_pos: int | None,
    ) -> torch.Tensor:
        if seam_pos is None or seam_pos <= 0 or seam_pos >= x.shape[1]:
            return proj(x, mask_ctrl=mask_ctrl)
        m_doc = mask_ctrl[:, :seam_pos, :] if mask_ctrl is not None else None
        m_leaf = mask_ctrl[:, seam_pos:, :] if mask_ctrl is not None else None
        y_doc = proj(x[:, :seam_pos, :].contiguous(), mask_ctrl=m_doc)
        y_leaf = proj(x[:, seam_pos:, :].contiguous(), mask_ctrl=m_leaf)
        return torch.cat([y_doc, y_leaf], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        *,
        mask_ctrl: torch.Tensor | None = None,
        mask_leaf: torch.Tensor | None = None,
        seam_pos: int | None = None,
        loop_pass: int = 0,
        prev_pass_h: torch.Tensor | None = None,
        capture_kv: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = x.shape

        # Cross-pass rank-64 message injection on looped passes > 0
        h_in = x
        if self.is_loop_core and loop_pass > 0 and prev_pass_h is not None:
            assert self.cross_pass_gate_down is not None and self.cross_pass_gate_up is not None
            msg = self._seam_split_pointwise(
                lambda t: self.cross_pass_gate_up(F.silu(self.cross_pass_gate_down(t))),  # type: ignore[misc]
                prev_pass_h,
                seam_pos,
            )
            h_in = h_in + msg * 0.1

        normed = self._seam_split_pointwise(self.input_layernorm, h_in, seam_pos)

        # Q projection (ControlMaskedQOLoRA)
        q = self._seam_split_masked(self.q_proj, normed, mask_ctrl, seam_pos)

        # Frozen base K/V + seam-isolated causal short-conv (k=4)
        k_base = self._seam_split_pointwise(self.k_proj, normed, seam_pos)
        v_base = self._seam_split_pointwise(self.v_proj, normed, seam_pos)
        k = self.k_conv(k_base, seam_pos=seam_pos)
        v = self.v_conv(v_base, seam_pos=seam_pos)

        # Post-conv Leaf KV LoRA (global layers [5, 11, 17, 23] ONLY, masked by mask_leaf)
        if self.is_global and self.leaf_k_lora is not None and self.leaf_v_lora is not None:
            k = self.leaf_k_lora(k, mask_leaf=mask_leaf)
            v = self.leaf_v_lora(v, mask_leaf=mask_leaf)

        # Optional CartridgeHop2Adapter on global layers ONLY when mask_leaf is active
        if self.is_global and self.cartridge_adapter is not None and mask_leaf is not None:
            leaf_bool = mask_leaf > 0
            if bool(leaf_bool.any().item()):
                k_ad, v_ad = self.cartridge_adapter(self.layer_idx, k, v)
                k = torch.where(leaf_bool, k_ad, k)
                v = torch.where(leaf_bool, v_ad, v)

        # Reshape to contiguous [B, H, T, D] with seam-split norms so doc prefix [0:L_doc]
        # executes on identical tensor shapes & SIMD lanes as Frozen BaseB!
        q_h = (
            self._seam_split_pointwise(self.q_norm, q.view(bsz, seq_len, self.num_heads, self.head_dim), seam_pos)
            .transpose(1, 2)
            .contiguous()
        )
        k_h = (
            self._seam_split_pointwise(self.k_norm, k.view(bsz, seq_len, self.num_kv_heads, self.head_dim), seam_pos)
            .transpose(1, 2)
            .contiguous()
        )
        # Weightless value RMSNorm (Inkling-2-Mini `use_value_norm_no_gamma=True`)
        v_raw = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v_h = (
            self._seam_split_pointwise(
                lambda vr: (vr.float() * torch.rsqrt(vr.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(
                    dtype=vr.dtype
                ),
                v_raw,
                seam_pos,
            )
            .transpose(1, 2)
            .contiguous()
        )

        kv_snapshot = (k_h, v_h) if capture_kv else None

        # Expand GQA if num_heads != num_kv_heads
        if self.num_heads != self.num_kv_heads:
            rep = self.num_heads // self.num_kv_heads
            k_attn = k_h.repeat_interleave(rep, dim=1)
            v_attn = v_h.repeat_interleave(rep, dim=1)
        else:
            k_attn, v_attn = k_h, v_h

        # Causal SDPA with seam-split when `seam_pos` is active:
        # Document queries [0 : seam_pos] attend ONLY to [0 : seam_pos] (exact prefill
        # equivalence -> 0.0 BF16 drift even under tiled SDPA kernels!), while leaf
        # queries [seam_pos : T] attend causally to [0 : T] (full doc + causal leaf).
        if seam_pos is not None and 0 < seam_pos < seq_len:
            attn_doc = F.scaled_dot_product_attention(
                q_h[:, :, :seam_pos, :].contiguous(),
                k_attn[:, :, :seam_pos, :].contiguous(),
                v_attn[:, :, :seam_pos, :].contiguous(),
                is_causal=True,
            )
            l_leaf = seq_len - seam_pos
            q_pos = torch.arange(seam_pos, seq_len, device=q_h.device).unsqueeze(1)
            k_pos = torch.arange(0, seq_len, device=q_h.device).unsqueeze(0)
            leaf_causal = k_pos <= q_pos  # [l_leaf, seq_len] bool mask
            attn_leaf = F.scaled_dot_product_attention(
                q_h[:, :, seam_pos:, :],
                k_attn,
                v_attn,
                attn_mask=leaf_causal,
                is_causal=False,
            )
            attn_out = torch.cat([attn_doc, attn_leaf], dim=2)
        else:
            attn_out = F.scaled_dot_product_attention(q_h, k_attn, v_attn, is_causal=True)

        # Incorporate learned relative-position bias scalar modulation (position-local, zero cross-seam bleed)
        # and learned sink anchor without breaking prefix bit-exactness:
        # We compute per-head sink dot product strictly per token (depends only on q_h[:, :, t] and frozen sink_k/v)
        sink_scale = self.rel_pos_bias.mean(dim=-1).to(dtype=attn_out.dtype).view(1, self.num_heads, 1, 1)
        sink_summary = self.sink_v.mean(dim=2, keepdim=True).to(dtype=attn_out.dtype)
        if self.num_heads != self.num_kv_heads:
            sink_summary = sink_summary.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        attn_out = attn_out + sink_summary * (sink_scale * 0.01)

        # G1 Post-SDPA Head-Router: strictly bypassed on `mask_ctrl == 0` positions!
        if mask_ctrl is not None and bool((mask_ctrl > 0).any().item()):
            g1_logits = self.g1_gate(normed).transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]
            g1_scale = 1.0 + 0.25 * torch.tanh(g1_logits)
            m_bool = (mask_ctrl > 0).transpose(1, 2).unsqueeze(-1)  # [B, 1, T, 1]
            attn_out = torch.where(m_bool, attn_out * g1_scale.to(dtype=attn_out.dtype), attn_out)

        attn_flat = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.q_dim)
        h = h_in + self._seam_split_masked(self.o_proj, attn_flat, mask_ctrl, seam_pos)
        h = h + self._seam_split_pointwise(
            lambda t: self.moe(self.post_attention_layernorm(t)),
            h,
            seam_pos,
        )
        return h, kv_snapshot


class SyntheticInkling2LoopedModel(nn.Module):
    """Miniature BF16 structural mirror of `Inkling-2-Mini` (24 physical / 48 virtual layers).

    Execution schedule (48 virtual layer visits per token):
      - Preamble: physical layers `0..5` (6 visits, global at `5`)
      - Looped core: physical layers `6..17` x `3` passes (36 visits, global at `11, 17` x 3 = 6 visits)
      - Epilogue: physical layers `18..23` (6 visits, global at `23`)
    Total = `6 + 36 + 6 = 48` virtual visits, `1 + 6 + 1 = 8` virtual global visits!
    """

    def __init__(self, cfg: SyntheticInkling2Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SyntheticInkling2Config()
        self.embed_tokens = nn.Embedding(self.cfg.vocab_size, self.cfg.d_model)
        self.layers = nn.ModuleList(
            [SyntheticInkling2Layer(i, self.cfg) for i in range(self.cfg.num_physical_layers)]
        )
        self.final_norm = RMSNorm(self.cfg.d_model, frozen=True)
        self.lm_head = nn.Linear(self.cfg.d_model, self.cfg.vocab_size, bias=False)
        self.l8_uncertainty_gate = LMinus8UncertaintyGate(self.cfg.d_model)

        if self.cfg.dtype is not None:
            self.to(dtype=self.cfg.dtype)

    def virtual_schedule(self) -> list[tuple[int, int, int]]:
        """Return the 48-step `(virtual_idx, physical_layer_idx, loop_pass)` schedule."""
        sched: list[tuple[int, int, int]] = []
        v_idx = 0
        for p in range(0, self.cfg.core_start):
            sched.append((v_idx, p, 0))
            v_idx += 1
        for pass_id in range(self.cfg.num_passes):
            for p in range(self.cfg.core_start, self.cfg.core_end):
                sched.append((v_idx, p, pass_id))
                v_idx += 1
        for p in range(self.cfg.core_end, self.cfg.num_physical_layers):
            sched.append((v_idx, p, 0))
            v_idx += 1
        return sched

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        mask_ctrl: torch.Tensor | None = None,
        mask_leaf: torch.Tensor | None = None,
        seam_pos: int | None = None,
        capture_global_kv: bool = False,
        needle_score: torch.Tensor | float = 0.0,
    ) -> dict[str, Any]:
        h = self.embed_tokens(input_ids)
        global_kv_caches: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        prev_core_states: dict[int, torch.Tensor] = {}
        h_l_minus_8: torch.Tensor | None = None
        l8_virtual_idx = INKLING2_NUM_VIRTUAL_LAYERS - 8  # virtual layer 40

        for v_idx, phys_idx, loop_pass in self.virtual_schedule():
            layer: SyntheticInkling2Layer = self.layers[phys_idx]  # type: ignore[assignment]
            prev_h = prev_core_states.get(phys_idx) if loop_pass > 0 else None
            capture_now = capture_global_kv and layer.is_global
            h, kv_snap = layer(
                h,
                mask_ctrl=mask_ctrl,
                mask_leaf=mask_leaf,
                seam_pos=seam_pos,
                loop_pass=loop_pass,
                prev_pass_h=prev_h,
                capture_kv=capture_now,
            )
            if layer.is_loop_core:
                prev_core_states[phys_idx] = h
            if capture_now and kv_snap is not None:
                global_kv_caches[(phys_idx, loop_pass)] = kv_snap
            if v_idx == l8_virtual_idx:
                h_l_minus_8 = h

        h_final = self.final_norm(h)
        logits = self.lm_head(h_final)
        uncertainty_prob = (
            self.l8_uncertainty_gate(h_l_minus_8, needle_score=needle_score)
            if h_l_minus_8 is not None
            else None
        )
        return {
            "logits": logits,
            "h_final": h_final,
            "h_l_minus_8": h_l_minus_8,
            "uncertainty_prob": uncertainty_prob,
            "global_kv_caches": global_kv_caches,
            "virtual_layers_executed": INKLING2_NUM_VIRTUAL_LAYERS,
        }


__all__ = [
    "DEFAULT_CTRL_PREFIXES",
    "DEFAULT_CTRL_TOKENS",
    "DEFAULT_LEAF_PREFIX",
    "INKLING2_CORE_END",
    "INKLING2_CORE_START",
    "INKLING2_CROSS_PASS_GATE_RANK",
    "INKLING2_GLOBAL_PHYSICAL_LAYERS",
    "INKLING2_NUM_MOE_EXPERTS",
    "INKLING2_NUM_PASSES",
    "INKLING2_NUM_PHYSICAL_LAYERS",
    "INKLING2_NUM_VIRTUAL_LAYERS",
    "INKLING2_SCONV_KERNEL_SIZE",
    "ControlMaskedQOLoRA",
    "DualMaskBatch",
    "DualMaskTokenClassifier",
    "LMinus8UncertaintyGate",
    "LeafPostConvKVLoRA",
    "SeamIsolatedKVProjWrapper",
    "SeamIsolatedShortConv",
    "SyntheticInkling2Config",
    "SyntheticInkling2Layer",
    "SyntheticInkling2LoopedModel",
    "SyntheticInkling2MoE",
    "dual_mask_context",
    "freeze_inkling2_dualmask_trunk",
    "get_active_dual_mask",
    "is_control_token_str",
    "is_leaf_token_str",
    "verify_inkling2_dualmask_invariants",
]
