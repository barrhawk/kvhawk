"""Frozen Shared Typed Interface Contracts for KVHawk v0.6.0 (Zero-PyTorch CPU Default).

This module defines the immutable dataclasses, protocols, and validation helpers shared
across all v0.6.0 subsystems:
  - W4A16/W8A16 Gemma-4 26B-A4B local quantization & single-pool CUDA-Graph execution
  - Open System-1 `/v1/judge` (`Bool`/`Choice`/`Score`/`Batch`) + `lm_head[answer_ids]` slicing
  - Gear-1 pass-by-reference zero-copy DMA block handles (`POST /v1/dma/blocks`)
  - Unified 3-mode AI gateway (`local_only`, `self_hosted`, `managed_hybrid`)
  - Salient zero-CoT `.kvlayer` erratum payloads (`arXiv:2606.17107`)

Hard invariant: ZERO `torch`, `triton`, or `transformers` imports at module load time.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol, Sequence, runtime_checkable

SYSTEM1_CONTRACTS_SCHEMA: str = "kvhawk.system1_contracts/v1"

QuantMode = Literal["bf16", "w4a16_experts", "w4a16_all"]
LmHeadMode = Literal["bf16", "w8a16_tied", "w8a16_untied"]
KCodecMode = Literal["2b_qjl", "pure3b_lloyd_max"]
JudgeMode = Literal["bool", "choice", "score"]
GatewayMode = Literal["local_only", "self_hosted", "managed_hybrid"]
EscalationRoute = Literal["local", "self_hosted", "managed"]
ErratumMode = Literal["none", "dry", "salient"]

VALID_QUANT_MODES: frozenset[str] = frozenset({"bf16", "w4a16_experts", "w4a16_all"})
VALID_LM_HEAD_MODES: frozenset[str] = frozenset({"bf16", "w8a16_tied", "w8a16_untied"})
VALID_K_CODEC_MODES: frozenset[str] = frozenset({"2b_qjl", "pure3b_lloyd_max"})
VALID_JUDGE_MODES: frozenset[str] = frozenset({"bool", "choice", "score"})
VALID_GATEWAY_MODES: frozenset[str] = frozenset({"local_only", "self_hosted", "managed_hybrid"})
VALID_ESCALATION_ROUTES: frozenset[str] = frozenset({"local", "self_hosted", "managed"})
VALID_ERRATUM_MODES: frozenset[str] = frozenset({"none", "dry", "salient"})

DEFAULT_MAX_JUDGE_BATCH: int = 32
DEFAULT_MAX_ERRATUM_TOKENS: int = 32


def _as_int_tuple(vals: Sequence[int] | None) -> tuple[int, ...] | None:
    if vals is None:
        return None
    return tuple(int(v) for v in vals)


def _as_str_tuple(vals: Sequence[str] | None) -> tuple[str, ...]:
    if not vals:
        return ()
    return tuple(str(v) for v in vals)


# ---------------------------------------------------------------------------
# 1. Engine Forward Contract (Shared Between Engine, Speculator & /v1/judge)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EngineForwardSpec:
    """Immutable execution descriptor for a single forward / judge / verify pass.

    Fields:
      - `quant_mode`: `"bf16"`, `"w4a16_experts"` (`15.43 GiB`), or `"w4a16_all"` (`13.15 GiB`).
      - `lm_head_mode`: `"bf16"`, `"w8a16_tied"`, or `"w8a16_untied"`.
      - `use_cuda_graph`: Whether to dispatch via the single shared CUDA graph pool.
      - `graph_pool`: Opaque `torch.cuda.graph_pool_handle()` shared across all captured
        `C in {1, 5, 9, 17, 33}` + `1q` + `16q` graphs so pools never duplicate HBM workspaces.
      - `answer_token_ids`: Optional vocabulary token subset for `lm_head.weight[answer_ids]`
        slicing (`~56 KB` vs `1.48 GB` = `26,000x` smaller on `/v1/judge`).
      - `block_diag_lengths`: Optional per-question token lengths inside Pool 1 for a
        block-diagonal causal mask (`sum(block_diag_lengths) == T_pool1`, `0` cross-bleed).
      - `extract_layer_offset`: Optional hidden-state tap offset from final layer (e.g. `-8`
        for the `L-8` read-only WSM 3-head hop probe; `None` disables tap).
      - `k_codec_mode`: `"2b_qjl"` (default TurboQuant) or `"pure3b_lloyd_max"` (`LowRAM` opt-in).
    """

    quant_mode: QuantMode = "w4a16_experts"
    lm_head_mode: LmHeadMode = "bf16"
    use_cuda_graph: bool = True
    graph_pool: Any = None
    answer_token_ids: tuple[int, ...] | None = None
    block_diag_lengths: tuple[int, ...] | None = None
    extract_layer_offset: int | None = -8
    k_codec_mode: KCodecMode = "2b_qjl"

    def __post_init__(self) -> None:
        if self.quant_mode not in VALID_QUANT_MODES:
            raise ValueError(f"Invalid quant_mode={self.quant_mode!r}")
        if self.lm_head_mode not in VALID_LM_HEAD_MODES:
            raise ValueError(f"Invalid lm_head_mode={self.lm_head_mode!r}")
        if self.k_codec_mode not in VALID_K_CODEC_MODES:
            raise ValueError(f"Invalid k_codec_mode={self.k_codec_mode!r}")
        if self.answer_token_ids is not None:
            tids = tuple(int(x) for x in self.answer_token_ids)
            if not tids:
                raise ValueError("answer_token_ids cannot be an empty sequence (pass None for full vocab)")
            if any(x < 0 for x in tids):
                raise ValueError(f"answer_token_ids must be non-negative, got {tids}")
            object.__setattr__(self, "answer_token_ids", tids)
        if self.block_diag_lengths is not None:
            lens = tuple(int(x) for x in self.block_diag_lengths)
            if not lens or any(x <= 0 for x in lens):
                raise ValueError(f"block_diag_lengths must contain positive ints, got {lens}")
            object.__setattr__(self, "block_diag_lengths", lens)
        if self.extract_layer_offset is not None and int(self.extract_layer_offset) > 0:
            raise ValueError(
                f"extract_layer_offset must be <= 0 (offset from final layer, e.g. -8), got {self.extract_layer_offset}"
            )

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize JSON-safe fields (omitting opaque CUDA graph pool handle)."""
        return {
            "quant_mode": self.quant_mode,
            "lm_head_mode": self.lm_head_mode,
            "use_cuda_graph": bool(self.use_cuda_graph),
            "has_graph_pool": self.graph_pool is not None,
            "answer_token_ids": list(self.answer_token_ids) if self.answer_token_ids is not None else None,
            "block_diag_lengths": list(self.block_diag_lengths) if self.block_diag_lengths is not None else None,
            "extract_layer_offset": self.extract_layer_offset,
            "k_codec_mode": self.k_codec_mode,
        }


# ---------------------------------------------------------------------------
# 2. Open System-1 `/v1/judge` Contracts (Bool / Choice / Score / Batch)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class JudgeQuestion:
    """Single zero-CoT System-1 judgment query executed over pinned Pool 0 context."""

    question_id: str
    prompt: str
    mode: JudgeMode = "bool"
    choices: tuple[str, ...] = ("yes", "no")
    answer_token_ids: tuple[int, ...] | None = None
    scale_min: float = 0.0
    scale_max: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.question_id).strip():
            raise ValueError("question_id must be non-empty")
        if not str(self.prompt).strip():
            raise ValueError("prompt must be non-empty")
        if self.mode not in VALID_JUDGE_MODES:
            raise ValueError(f"Invalid JudgeQuestion.mode={self.mode!r}")
        ch = _as_str_tuple(self.choices)
        if self.mode == "bool" and not ch:
            ch = ("yes", "no")
        elif self.mode == "score" and not ch:
            ch = ("0", "1", "2", "3", "4")
        if len(ch) < 2:
            raise ValueError(f"JudgeQuestion requires >= 2 choices, got {ch}")
        object.__setattr__(self, "choices", ch)
        if self.answer_token_ids is not None:
            tids = _as_int_tuple(self.answer_token_ids)
            assert tids is not None
            if len(tids) != len(ch):
                raise ValueError(f"len(answer_token_ids)={len(tids)} != len(choices)={len(ch)}")
            object.__setattr__(self, "answer_token_ids", tids)
        if float(self.scale_max) < float(self.scale_min):
            raise ValueError(f"scale_max ({self.scale_max}) < scale_min ({self.scale_min})")

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "prompt": self.prompt,
            "mode": self.mode,
            "choices": list(self.choices),
            "answer_token_ids": list(self.answer_token_ids) if self.answer_token_ids is not None else None,
            "scale_min": float(self.scale_min),
            "scale_max": float(self.scale_max),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> JudgeQuestion:
        mode = str(payload.get("mode", "bool")).lower()
        default_choices: tuple[str, ...]
        if mode == "bool":
            default_choices = ("yes", "no")
        elif mode == "score":
            default_choices = ("0", "1", "2", "3", "4")
        else:
            default_choices = ()
        raw_choices = payload.get("choices")
        choices = tuple(str(c) for c in raw_choices) if raw_choices is not None else default_choices
        raw_tids = payload.get("answer_token_ids")
        return cls(
            question_id=str(payload.get("question_id") or payload.get("id") or "q0"),
            prompt=str(payload["prompt"]),
            mode=mode,  # type: ignore[arg-type]
            choices=choices,
            answer_token_ids=tuple(int(x) for x in raw_tids) if raw_tids is not None else None,
            scale_min=float(payload.get("scale_min", 0.0)),
            scale_max=float(payload.get("scale_max", 1.0)),
            metadata=dict(payload.get("metadata") or {}),
        )


@dataclass(frozen=True)
class JudgeRequest:
    """Batch request for `POST /v1/judge` (`N = 1..32` questions in one Pool 1 pass)."""

    questions: tuple[JudgeQuestion, ...]
    workspace: str | None = None
    cartridge_id: str | None = None
    tenant_id: str | None = None
    temperature: float = 1.0
    include_l8_probe: bool = True
    erratum_mode: ErratumMode = "salient"
    max_erratum_tokens: int = DEFAULT_MAX_ERRATUM_TOKENS

    def __post_init__(self) -> None:
        qs = tuple(self.questions)
        if not (1 <= len(qs) <= DEFAULT_MAX_JUDGE_BATCH):
            raise ValueError(f"JudgeRequest requires 1..{DEFAULT_MAX_JUDGE_BATCH} questions, got {len(qs)}")
        object.__setattr__(self, "questions", qs)
        if float(self.temperature) <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if self.erratum_mode not in VALID_ERRATUM_MODES:
            raise ValueError(f"Invalid erratum_mode={self.erratum_mode!r}")
        if int(self.max_erratum_tokens) < 0:
            raise ValueError(f"max_erratum_tokens must be >= 0, got {self.max_erratum_tokens}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "questions": [q.to_dict() for q in self.questions],
            "workspace": self.workspace,
            "cartridge_id": self.cartridge_id,
            "tenant_id": self.tenant_id,
            "temperature": float(self.temperature),
            "include_l8_probe": bool(self.include_l8_probe),
            "erratum_mode": self.erratum_mode,
            "max_erratum_tokens": int(self.max_erratum_tokens),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> JudgeRequest:
        raw_qs = payload.get("questions")
        if raw_qs is None and "prompt" in payload:
            raw_qs = [payload]
        if not isinstance(raw_qs, list) or not raw_qs:
            raise ValueError("JudgeRequest requires a non-empty 'questions' list or single 'prompt'")
        qs = tuple(
            q if isinstance(q, JudgeQuestion) else JudgeQuestion.from_dict(dict(q))
            for q in raw_qs
        )
        return cls(
            questions=qs,
            workspace=str(payload["workspace"]) if payload.get("workspace") is not None else None,
            cartridge_id=str(payload["cartridge_id"]) if payload.get("cartridge_id") is not None else None,
            tenant_id=str(payload["tenant_id"]) if payload.get("tenant_id") is not None else None,
            temperature=float(payload.get("temperature", 1.0)),
            include_l8_probe=bool(payload.get("include_l8_probe", True)),
            erratum_mode=str(payload.get("erratum_mode", "salient")),  # type: ignore[arg-type]
            max_erratum_tokens=int(payload.get("max_erratum_tokens", DEFAULT_MAX_ERRATUM_TOKENS)),
        )


@dataclass(frozen=True)
class JudgeResult:
    """Calibrated single-question output from `System1JudgeEngine` + `L-8` WSM probe."""

    question_id: str
    mode: JudgeMode
    label: str
    probs: dict[str, float]
    expected_score: float
    entropy: float
    p_sufficient: float
    p_hop_flips: float
    p_escalate: float
    latency_ms: float
    backend: str = "cpu_fallback"
    calibrated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in VALID_JUDGE_MODES:
            raise ValueError(f"Invalid JudgeResult.mode={self.mode!r}")
        for name, val in (
            ("p_sufficient", self.p_sufficient),
            ("p_hop_flips", self.p_hop_flips),
            ("p_escalate", self.p_escalate),
        ):
            fv = float(val)
            if not (0.0 <= fv <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {fv}")
        if float(self.entropy) < -1e-9:
            raise ValueError(f"entropy must be >= 0, got {self.entropy}")
        if float(self.latency_ms) < 0.0:
            raise ValueError(f"latency_ms must be >= 0, got {self.latency_ms}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "mode": self.mode,
            "label": self.label,
            "probs": {str(k): round(float(v), 6) for k, v in self.probs.items()},
            "expected_score": round(float(self.expected_score), 6),
            "entropy": round(float(self.entropy), 6),
            "p_sufficient": round(float(self.p_sufficient), 6),
            "p_hop_flips": round(float(self.p_hop_flips), 6),
            "p_escalate": round(float(self.p_escalate), 6),
            "latency_ms": round(float(self.latency_ms), 4),
            "backend": self.backend,
            "calibrated": bool(self.calibrated),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class JudgeBatchResponse:
    """Batch response returned by `System1JudgeEngine.judge_batch` & `POST /v1/judge`."""

    results: tuple[JudgeResult, ...]
    batch_latency_ms: float
    per_question_ms: float
    pool0_tokens: int = 0
    pool1_tokens: int = 0
    lm_head_sliced: bool = True
    backend: str = "cpu_fallback"
    erratum_tokens: int = 0
    erratum_mode: ErratumMode = "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SYSTEM1_CONTRACTS_SCHEMA,
            "results": [r.to_dict() for r in self.results],
            "batch_latency_ms": round(float(self.batch_latency_ms), 4),
            "per_question_ms": round(float(self.per_question_ms), 4),
            "pool0_tokens": int(self.pool0_tokens),
            "pool1_tokens": int(self.pool1_tokens),
            "lm_head_sliced": bool(self.lm_head_sliced),
            "backend": self.backend,
            "erratum_tokens": int(self.erratum_tokens),
            "erratum_mode": self.erratum_mode,
        }


# ---------------------------------------------------------------------------
# 3. Gear-1 Zero-Copy DMA Pass-by-Reference Contracts (`POST /v1/dma/blocks`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DMABlockRef:
    """Pass-by-reference block descriptor resolved via `mmap`/`memcpy` in `< 0.1 ms`."""

    block_id: int
    source: str
    byte_offset: int
    byte_length: int
    token_count: int
    sha256_prefix: str
    layer_id: str = "base"
    tenant_id: str | None = None
    tombstoned: bool = False
    text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DMABlockRequest:
    """Request to resolve one or more block IDs by reference (`POST /v1/dma/blocks`)."""

    block_ids: tuple[int, ...]
    workspace: str | None = None
    tenant_id: str | None = None
    include_text: bool = False
    allow_tombstoned: bool = False

    def __post_init__(self) -> None:
        bids = tuple(int(b) for b in self.block_ids)
        if not bids:
            raise ValueError("DMABlockRequest requires at least one block_id")
        object.__setattr__(self, "block_ids", bids)


@dataclass(frozen=True)
class DMABlockResponse:
    """Response from Gear-1 zero-copy block handle resolver."""

    refs: tuple[DMABlockRef, ...]
    missing_block_ids: tuple[int, ...] = ()
    tombstoned_skipped: tuple[int, ...] = ()
    resolve_ms: float = 0.0
    zero_copy_mmap: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SYSTEM1_CONTRACTS_SCHEMA,
            "refs": [r.to_dict() for r in self.refs],
            "missing_block_ids": list(self.missing_block_ids),
            "tombstoned_skipped": list(self.tombstoned_skipped),
            "resolve_ms": round(float(self.resolve_ms), 4),
            "zero_copy_mmap": bool(self.zero_copy_mmap),
        }


# ---------------------------------------------------------------------------
# 4. Salient `.kvlayer` Erratum & Unified 3-Mode Gateway Contracts
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ErratumPayload:
    """Bounded `<= 32`-token `.kvlayer` tombstone override tail (`arXiv:2606.17107`)."""

    mode: ErratumMode
    tombstoned_block_ids: tuple[int, ...]
    text: str
    token_count: int
    truncated: bool = False

    def __post_init__(self) -> None:
        if self.mode not in VALID_ERRATUM_MODES:
            raise ValueError(f"Invalid ErratumPayload.mode={self.mode!r}")
        if int(self.token_count) < 0:
            raise ValueError(f"token_count must be >= 0, got {self.token_count}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "tombstoned_block_ids": list(self.tombstoned_block_ids),
            "text": self.text,
            "token_count": int(self.token_count),
            "truncated": bool(self.truncated),
        }


@dataclass(frozen=True)
class EscalationDecision:
    """Routing decision emitted by the Unified 3-Mode Gateway (`local` / `self_hosted` / `managed`)."""

    route: EscalationRoute
    dma_block_ids: tuple[int, ...] = ()
    erratum_text: str = ""
    reason: str = ""
    p_sufficient: float = 1.0
    p_hop_flips: float = 0.0
    p_escalate: float = 0.0
    estimated_tokens_saved: int = 0

    def __post_init__(self) -> None:
        if self.route not in VALID_ESCALATION_ROUTES:
            raise ValueError(f"Invalid EscalationDecision.route={self.route!r}")
        object.__setattr__(self, "dma_block_ids", tuple(int(b) for b in self.dma_block_ids))
        for name, val in (
            ("p_sufficient", self.p_sufficient),
            ("p_hop_flips", self.p_hop_flips),
            ("p_escalate", self.p_escalate),
        ):
            fv = float(val)
            if not (0.0 <= fv <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {fv}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "dma_block_ids": list(self.dma_block_ids),
            "erratum_text": self.erratum_text,
            "reason": self.reason,
            "p_sufficient": round(float(self.p_sufficient), 6),
            "p_hop_flips": round(float(self.p_hop_flips), 6),
            "p_escalate": round(float(self.p_escalate), 6),
            "estimated_tokens_saved": int(self.estimated_tokens_saved),
        }


# ---------------------------------------------------------------------------
# 5. Shared Runtime Protocols (Decouple Engine, Judge, and Gateway Cleanly)
# ---------------------------------------------------------------------------
@runtime_checkable
class System1ForwardBackend(Protocol):
    """Protocol implemented by GPU/CPU model runners supporting sliced `lm_head` & block-diag Pool 1."""

    def forward_judge_batch(
        self,
        pool1_token_ids: Sequence[int],
        query_end_positions: Sequence[int],
        spec: EngineForwardSpec,
    ) -> dict[str, Any]:
        """Execute a single Pool 1 forward pass over pinned Pool 0 context.

        Returns a dict containing:
          - `logits`: array/tensor of shape `(N_questions, V_or_sliced)` at `query_end_positions`
          - `hidden_l8`: optional array/tensor of shape `(N_questions, hidden_size)` if `spec.extract_layer_offset`
          - `pool0_tokens`: int
          - `pool1_tokens`: int
          - `lm_head_sliced`: bool
          - `latency_ms`: float
        """
        ...


@runtime_checkable
class JudgeEngineProtocol(Protocol):
    """Protocol implemented by `System1JudgeEngine` and consumed by `server.py` and `gateway.py`."""

    def judge_batch(self, request: JudgeRequest) -> JudgeBatchResponse:
        ...


__all__ = [
    "DEFAULT_MAX_ERRATUM_TOKENS",
    "DEFAULT_MAX_JUDGE_BATCH",
    "DMABlockRef",
    "DMABlockRequest",
    "DMABlockResponse",
    "EngineForwardSpec",
    "ErratumMode",
    "ErratumPayload",
    "EscalationDecision",
    "EscalationRoute",
    "GatewayMode",
    "JudgeBatchResponse",
    "JudgeEngineProtocol",
    "JudgeMode",
    "JudgeQuestion",
    "JudgeRequest",
    "JudgeResult",
    "KCodecMode",
    "LmHeadMode",
    "QuantMode",
    "SYSTEM1_CONTRACTS_SCHEMA",
    "System1ForwardBackend",
    "VALID_ERRATUM_MODES",
    "VALID_ESCALATION_ROUTES",
    "VALID_GATEWAY_MODES",
    "VALID_JUDGE_MODES",
    "VALID_K_CODEC_MODES",
    "VALID_LM_HEAD_MODES",
    "VALID_QUANT_MODES",
]
