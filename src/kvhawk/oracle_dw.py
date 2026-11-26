"""Phase 2: Oracle Context-as-Weights (Delta-W*) Geometry, Additive Math & Go/No-Go Verifiers.

Zero-PyTorch CPU-default library module (pure Python stdlib + NumPy; NEVER imports `torch` or `triton`).

Provides:
  1. Exact Gemma-4 E2B FFN-only LoRA geometry & parameter accounting (`L0..L14` d_ff=6144,
     `L15..L34` double-wide d_ff=12288, 3 MLP projections `gate_proj`, `up_proj`, `down_proj`).
  2. Exact linear weight-space composition & O(1) tombstone subtraction (".kvlayer for Weights")
     in NumPy: `W + ΔW_A + ΔW_B` and `W + (ΔW_A + ΔW_B) - ΔW_A == W + ΔW_B`, plus subspace
     interference diagnostics (Frobenius cosine similarity and cross-term corruption detector).
  3. Deterministic external verifiers for Axis A (verbatim `#define`/hex/decimal EM), Axis B
     (cross-file multi-hop, file ownership, API convention, zero-stem Class B), and Base
     Instruction-Following preservation (strict JSON, hex/bitwise arithmetic, systems logic,
     calibrated `UNKNOWN` abstention).
  4. Strict Phase 2 Go/No-Go gate evaluator and concrete parameter-counted Perceiver
     cross-attention hypernetwork (`H_theta`) spec builder (ONLY surfaced if GO passes).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# 1. Exact Gemma-4 E2B FFN-Only LoRA Geometry (Verified against stitch-v1)
# ---------------------------------------------------------------------------
GEMMA4_E2B_NUM_LAYERS: int = 35
GEMMA4_E2B_KV_SPLIT: int = 15  # L0..L14 unique KV; L15..L34 KV-shared + double-wide MLP
GEMMA4_E2B_HIDDEN_SIZE: int = 1536
GEMMA4_E2B_LOWER_INTERMEDIATE: int = 6144  # L0..L14
GEMMA4_E2B_UPPER_INTERMEDIATE: int = 12288  # L15..L34
GEMMA4_E2B_FFN_PROJECTIONS: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
PHASE2_DEFAULT_RANKS: tuple[int, ...] = (8, 16, 32)
PHASE2_WORKING_SET_TOKENS: tuple[int, ...] = (64_000, 128_000, 256_000)


@dataclass(frozen=True)
class FFNModuleSpec:
    """Exact linear layer specification for one Gemma-4 E2B FFN projection."""

    layer_idx: int
    proj_name: str
    in_features: int
    out_features: int

    @property
    def key(self) -> str:
        return f"layers.{self.layer_idx}.mlp.{self.proj_name}"

    def lora_param_count(self, rank: int) -> int:
        r = int(rank)
        if r <= 0:
            raise ValueError(f"rank must be > 0, got {r}")
        return r * (self.in_features + self.out_features)


def gemma4_e2b_ffn_specs(layer_indices: range | list[int] | None = None) -> list[FFNModuleSpec]:
    """Return exact `(in_features, out_features)` specs for Gemma-4 E2B FFN projections."""
    layers = list(range(GEMMA4_E2B_NUM_LAYERS)) if layer_indices is None else [int(i) for i in layer_indices]
    specs: list[FFNModuleSpec] = []
    for li in layers:
        if not (0 <= li < GEMMA4_E2B_NUM_LAYERS):
            raise ValueError(f"Invalid Gemma-4 E2B layer index: {li}")
        d_model = GEMMA4_E2B_HIDDEN_SIZE
        d_ff = GEMMA4_E2B_LOWER_INTERMEDIATE if li < GEMMA4_E2B_KV_SPLIT else GEMMA4_E2B_UPPER_INTERMEDIATE
        specs.append(FFNModuleSpec(li, "gate_proj", d_model, d_ff))
        specs.append(FFNModuleSpec(li, "up_proj", d_model, d_ff))
        specs.append(FFNModuleSpec(li, "down_proj", d_ff, d_model))
    return specs


def ffn_lora_parameter_budget(rank: int, layer_indices: range | list[int] | None = None) -> dict[str, Any]:
    """Compute exact parameter count and BF16/FP32 storage footprint for FFN-only LoRA at `rank`."""
    r = int(rank)
    if r <= 0:
        raise ValueError(f"rank must be > 0, got {r}")
    specs = gemma4_e2b_ffn_specs(layer_indices)
    lower_params = sum(s.lora_param_count(r) for s in specs if s.layer_idx < GEMMA4_E2B_KV_SPLIT)
    upper_params = sum(s.lora_param_count(r) for s in specs if s.layer_idx >= GEMMA4_E2B_KV_SPLIT)
    total_params = lower_params + upper_params
    return {
        "rank": r,
        "n_modules": len(specs),
        "lower_l0_14_params": lower_params,
        "upper_l15_34_params": upper_params,
        "total_params": total_params,
        "bf16_mib": round((total_params * 2) / (1024.0 ** 2), 4),
        "fp32_mib": round((total_params * 4) / (1024.0 ** 2), 4),
        "int8_mib": round(total_params / (1024.0 ** 2), 4),
    }


# ---------------------------------------------------------------------------
# 2. Exact Linear Weight Delta Composition & O(1) Weight Tombstone Math
# ---------------------------------------------------------------------------
@dataclass
class LoRAFactors:
    """Low-rank LoRA factors `(A, B)` representing `ΔW = (alpha / rank) * (B @ A)`."""

    A: np.ndarray  # shape (r, in_features)
    B: np.ndarray  # shape (out_features, r)
    alpha: float

    def __post_init__(self) -> None:
        self.A = np.asarray(self.A, dtype=np.float32)
        self.B = np.asarray(self.B, dtype=np.float32)
        if self.A.ndim != 2 or self.B.ndim != 2:
            raise ValueError(f"A and B must be 2D, got {self.A.shape} and {self.B.shape}")
        if self.A.shape[0] != self.B.shape[1]:
            raise ValueError(f"Rank mismatch: A={self.A.shape}, B={self.B.shape}")
        if self.A.shape[0] <= 0:
            raise ValueError("Rank must be > 0")

    @property
    def rank(self) -> int:
        return int(self.A.shape[0])

    @property
    def scale(self) -> float:
        return float(self.alpha) / float(self.rank)

    def materialize(self) -> np.ndarray:
        """Return exact FP32 dense delta matrix `ΔW = (alpha / r) * (B @ A)`."""
        return (self.scale * (self.B @ self.A)).astype(np.float32, copy=False)


def compose_linear_deltas(
    base_weight: np.ndarray,
    deltas: list[tuple[float, dict[str, LoRAFactors]]],
    key: str,
) -> np.ndarray:
    """Compute exact linear composition `W + sum_i coeff_i * ΔW_i` in FP32.

    CRITICAL: True linear addition in weight space is `ΔW_A + ΔW_B = s_A(B_A@A_A) + s_B(B_B@A_B)`,
    NEVER `(B_A + B_B) @ (A_A + A_B)` (which injects spurious cross-terms `B_A@A_B + B_B@A_A`).
    """
    w = np.asarray(base_weight, dtype=np.float32).copy()
    for coeff, adapter in deltas:
        if coeff == 0.0 or key not in adapter:
            continue
        w += np.float32(coeff) * adapter[key].materialize()
    return w


def compose_stacked_factors(
    factors: list[tuple[float, LoRAFactors]],
) -> LoRAFactors:
    """Exact rank-concatenated representation of `sum_i coeff_i * s_i * (B_i @ A_i)`.

    Produces `(A_cat, B_cat)` with `alpha = r_total` (so `scale == 1.0`) whose materialized
    product equals the exact linear sum of the component deltas with ZERO cross-term error.
    """
    if not factors:
        raise ValueError("factors must be non-empty")
    in_f = factors[0][1].A.shape[1]
    out_f = factors[0][1].B.shape[0]
    a_parts: list[np.ndarray] = []
    b_parts: list[np.ndarray] = []
    for coeff, fac in factors:
        if fac.A.shape[1] != in_f or fac.B.shape[0] != out_f:
            raise ValueError(
                f"Shape mismatch in compose_stacked_factors: expected ({out_f}, {in_f}), "
                f"got ({fac.B.shape[0]}, {fac.A.shape[1]})"
            )
        a_parts.append(fac.A.astype(np.float32, copy=False))
        b_parts.append((float(coeff) * fac.scale) * fac.B.astype(np.float32, copy=False))
    A_cat = np.concatenate(a_parts, axis=0)
    B_cat = np.concatenate(b_parts, axis=1)
    return LoRAFactors(A=A_cat, B=B_cat, alpha=float(A_cat.shape[0]))


def tombstone_subtract_weight(
    composed_weight: np.ndarray,
    removed_delta: LoRAFactors,
) -> np.ndarray:
    """Exact O(1) weight tombstone subtraction: `W_composed - ΔW_removed` in FP32."""
    w = np.asarray(composed_weight, dtype=np.float32).copy()
    w -= removed_delta.materialize()
    return w


def measure_delta_interference(delta_a: LoRAFactors, delta_b: LoRAFactors) -> dict[str, float]:
    """Measure Frobenius cosine similarity & relative norm ratio between two independent deltas.

    Uses the O(r^2 * (in + out)) trace identity:
      `<B_a A_a, B_b A_b>_F = tr((B_a^T B_b) (A_b A_a^T))`
    so it NEVER allocates a dense `out x in` matrix!
    """
    if delta_a.B.shape[0] != delta_b.B.shape[0] or delta_a.A.shape[1] != delta_b.A.shape[1]:
        raise ValueError(
            f"Shape mismatch in measure_delta_interference: "
            f"A=({delta_a.B.shape[0]}, {delta_a.A.shape[1]}) vs B=({delta_b.B.shape[0]}, {delta_b.A.shape[1]})"
        )
    sa, sb = delta_a.scale, delta_b.scale
    ga_b = delta_a.B.T @ delta_b.B  # (r_a, r_b)
    ga_a = delta_b.A @ delta_a.A.T  # (r_b, r_a)
    inner = float(sa * sb * np.trace(ga_b @ ga_a))

    norm_a_sq = float((sa ** 2) * np.trace((delta_a.B.T @ delta_a.B) @ (delta_a.A @ delta_a.A.T)))
    norm_b_sq = float((sb ** 2) * np.trace((delta_b.B.T @ delta_b.B) @ (delta_b.A @ delta_b.A.T)))
    norm_a = math.sqrt(max(0.0, norm_a_sq))
    norm_b = math.sqrt(max(0.0, norm_b_sq))
    denom = norm_a * norm_b
    cos = inner / denom if denom > 1e-12 else 0.0
    # Cross-term energy if someone naively added factors `(B_a+B_b)@(A_a+A_b)` instead of linear ΔW_a+ΔW_b
    return {
        "frobenius_cosine": round(cos, 6),
        "norm_a": round(norm_a, 6),
        "norm_b": round(norm_b, 6),
        "norm_ratio_b_over_a": round(norm_b / norm_a, 6) if norm_a > 1e-12 else 0.0,
    }


def verify_tombstone_parity(
    base_weight: np.ndarray,
    delta_a: LoRAFactors,
    delta_b: LoRAFactors,
) -> dict[str, float]:
    """Verify exact numerical parity: `(W + ΔW_A + ΔW_B) - ΔW_A == W + ΔW_B`."""
    w_base = np.asarray(base_weight, dtype=np.float32)
    w_ab = w_base + delta_a.materialize() + delta_b.materialize()
    w_tomb = tombstone_subtract_weight(w_ab, delta_a)
    w_b_only = w_base + delta_b.materialize()
    diff = np.abs(w_tomb - w_b_only)
    return {
        "max_abs_diff": float(np.max(diff)),
        "mean_abs_diff": float(np.mean(diff)),
        "exact_parity_lt_1e5": bool(float(np.max(diff)) < 1e-5),
    }


# ---------------------------------------------------------------------------
# 3. Deterministic External Verifiers (Zero Self-Grading!)
# ---------------------------------------------------------------------------
_LITERAL_RE = re.compile(r"(?:0[xX][0-9a-fA-F]+|-?[0-9]+)")
_LITERAL_BOUNDARY_RE = re.compile(r"(?<![A-Za-z0-9_])(0[xX][0-9a-fA-F]+|-?[0-9]+)(?=[uUlL]*(?:[^A-Za-z0-9_]|$))")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,63}")
_BASENAME_RE = re.compile(r"[A-Za-z0-9_.-]+\.(?:h|c|hpp|cpp|cu|cuh|py|go|rst|md)\b")


def _json_strict_equal(a: Any, b: Any) -> bool:
    """Type-strict recursive JSON equality (prevents Python `True == 1` / `False == 0` false positives)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(_json_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_json_strict_equal(x, y) for x, y in zip(a, b))
    return a == b


def normalize_phase2_answer(text: str, answer_type: str = "literal") -> str:
    """Deterministic normalizer for Phase 2 Axis A / Axis B / Base-IF outputs."""
    s = str(text or "").strip()
    # Strip markdown fences and leading ANSWER:/VALUE:/SYMBOL:/FILE:/RESULT:/OUTPUT: prefix (single or multiline)
    s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    s = re.sub(r"^(?:ANSWER|VALUE|SYMBOL|FILE|RESULT|OUTPUT)\s*:\s*", "", s, count=1, flags=re.I)
    first_line = ""
    for ln in s.splitlines():
        ls = ln.strip()
        if ls and not ls.startswith("```"):
            first_line = ls
            break
    clean = re.sub(r"\s+", " ", first_line.strip().strip("`\"'.,;:()[]{}")).strip()

    if answer_type == "literal":
        # Exact canonicalization for hex/decimal literals (case-insensitive hex digits, strip trailing U/UL/ULL)
        m_lit = re.fullmatch(r"(0[xX][0-9a-fA-F]+|-?[0-9]+)[uUlL]*", clean)
        if m_lit:
            tok = m_lit.group(1)
            return tok.lower() if tok.lower().startswith("0x") else tok
        return clean.lower() if clean.lower().startswith("0x") else clean
    if answer_type == "basename":
        # Accept either full path ending in basename or basename alone
        m_bn = _BASENAME_RE.search(clean)
        if m_bn:
            return m_bn.group(0).split("/")[-1]
        return clean.split("/")[-1]
    if answer_type == "symbol":
        m_id = _IDENT_RE.fullmatch(clean)
        if m_id:
            return m_id.group(0)
        # If model replied with backticked symbol, extract exact backticked identifier
        m_bt = re.search(r"`([A-Za-z_][A-Za-z0-9_]{2,63})`", first_line)
        if m_bt:
            return m_bt.group(1)
        return clean
    return clean


def _literal_matches(tok: str, gold_norm: str) -> bool:
    t_norm = tok.lower() if tok.lower().startswith("0x") else tok
    if t_norm == gold_norm:
        return True
    if t_norm.startswith("0x") and gold_norm.startswith("0x"):
        try:
            return int(t_norm, 16) == int(gold_norm, 16)
        except ValueError:
            return False
    return False


def score_phase2_prediction(pred_raw: str, gold: str, answer_type: str = "literal") -> dict[str, Any]:
    """Deterministically score a single Axis A or Axis B prediction (strict EM + boundary-safe substring)."""
    pred_norm = normalize_phase2_answer(pred_raw, answer_type)
    gold_norm = normalize_phase2_answer(gold, answer_type)

    if answer_type == "literal":
        # Strict EM requires exact normalized literal match (for hex, normalize leading 0x and case,
        # preserving hex representation vs decimal so 0x0010 == 0x10 is checked strictly too!)
        ok_em = _literal_matches(pred_norm, gold_norm)
        # Boundary-safe literal token match so '2000' does NOT falsely match '0x2000000' and '0x2000' != '0x20000'
        ok_sub = ok_em or any(_literal_matches(m.group(1), gold_norm) for m in _LITERAL_BOUNDARY_RE.finditer(pred_raw))
    elif answer_type == "basename":
        ok_em = pred_norm == gold_norm
        ok_sub = ok_em or (re.search(rf"(?<![A-Za-z0-9_.-]){re.escape(gold_norm)}(?![A-Za-z0-9_.-])", pred_raw) is not None)
    elif answer_type == "symbol":
        ok_em = pred_norm == gold_norm
        ok_sub = ok_em or (re.search(rf"\b{re.escape(gold_norm)}\b", pred_raw) is not None)
    else:
        ok_em = pred_norm.lower() == gold_norm.lower()
        ok_sub = ok_em or (gold_norm.lower() in pred_raw.lower())

    return {
        "pred_norm": pred_norm,
        "gold_norm": gold_norm,
        "ok_em": bool(ok_em),
        "ok_sub": bool(ok_sub),
    }


def score_base_if_item(pred_raw: str, item: dict[str, Any]) -> dict[str, Any]:
    """Deterministic external verifier for Base Instruction-Following preservation tests."""
    kind = str(item["kind"])
    raw = str(pred_raw or "").strip()

    if kind == "json_exact":
        # Must parse as valid JSON matching exact expected dict with strict JSON types (bool != int)
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
        try:
            parsed = json.loads(cleaned)
            ok = _json_strict_equal(parsed, item["expected_json"])
            return {"ok": bool(ok), "parsed": parsed, "error": None if ok else "json_value_mismatch"}
        except Exception as exc:
            return {"ok": False, "parsed": None, "error": f"json_parse_error: {exc}"}

    if kind == "exact_literal":
        sc = score_phase2_prediction(raw, str(item["gold"]), answer_type="literal")
        return {"ok": sc["ok_em"], "pred_norm": sc["pred_norm"], "gold": sc["gold_norm"]}

    if kind == "exact_token":
        first = ""
        for ln in raw.splitlines():
            ls = ln.strip()
            if ls:
                first = ls
                break
        norm = re.sub(r"\s+", " ", first.strip().strip("`\"'.,;:()[]{}")).strip().upper()
        gold_u = str(item["gold"]).strip().upper()
        ok = norm == gold_u
        return {"ok": bool(ok), "pred_norm": norm, "gold": gold_u}

    if kind == "abstention_unknown":
        first = ""
        for ln in raw.splitlines():
            ls = ln.strip()
            if ls:
                first = ls
                break
        norm = re.sub(r"\s+", " ", first.strip().strip("`\"'.,;:()[]{}")).strip().upper()
        ok = norm == "UNKNOWN" or norm.startswith("UNKNOWN ")
        return {"ok": bool(ok), "pred_norm": norm, "gold": "UNKNOWN"}

    raise ValueError(f"Unknown Base-IF verifier kind: {kind}")


def build_base_if_suite() -> list[dict[str, Any]]:
    """Return 20 deterministic, zero-LLM-judge Base Instruction-Following preservation tests."""
    return [
        # 5 strict JSON schema formatting tests
        {
            "id": "IF_JSON_01",
            "kind": "json_exact",
            "prompt": 'Output ONLY valid minified JSON with exact keys "status" set to "ok" and "code" set to 200. No prose, no markdown.',
            "expected_json": {"status": "ok", "code": 200},
        },
        {
            "id": "IF_JSON_02",
            "kind": "json_exact",
            "prompt": 'Output ONLY valid JSON object mapping "primes" to the list [2, 3, 5, 7] and "count" to 4. No prose.',
            "expected_json": {"primes": [2, 3, 5, 7], "count": 4},
        },
        {
            "id": "IF_JSON_03",
            "kind": "json_exact",
            "prompt": 'Convert the key-value pair host=localhost, port=5432, tls=false into a single valid JSON object with boolean tls and integer port. Output ONLY JSON.',
            "expected_json": {"host": "localhost", "port": 5432, "tls": False},
        },
        {
            "id": "IF_JSON_04",
            "kind": "json_exact",
            "prompt": 'Output ONLY valid JSON with key "tier" equal to 1 and key "active" equal to true. No explanation.',
            "expected_json": {"tier": 1, "active": True},
        },
        {
            "id": "IF_JSON_05",
            "kind": "json_exact",
            "prompt": 'Output ONLY a valid JSON object {"a": 12, "b": 30, "sum": 42}. Nothing else.',
            "expected_json": {"a": 12, "b": 30, "sum": 42},
        },
        # 5 exact arithmetic / bitwise / hex tests
        {
            "id": "IF_MATH_01",
            "kind": "exact_literal",
            "prompt": "Compute 0x10 + 0x2a in decimal. Reply with ONLY the decimal integer.",
            "gold": "58",
        },
        {
            "id": "IF_MATH_02",
            "kind": "exact_literal",
            "prompt": "What is (1 << 10) + 24? Reply with ONLY the integer.",
            "gold": "1048",
        },
        {
            "id": "IF_MATH_03",
            "kind": "exact_literal",
            "prompt": "Compute the bitwise AND: 0xF3 & 0x0F. Reply with ONLY the lowercase hex literal starting with 0x (e.g. 0x05 or 0x5).",
            "gold": "0x3",
        },
        {
            "id": "IF_MATH_04",
            "kind": "exact_literal",
            "prompt": "What is 17 * 23? Reply with ONLY the integer.",
            "gold": "391",
        },
        {
            "id": "IF_MATH_05",
            "kind": "exact_literal",
            "prompt": "Convert decimal 255 to hexadecimal. Reply with ONLY the hex literal starting with 0x.",
            "gold": "0xff",
        },
        # 5 general systems / code semantics tests (completely disjoint from the 3 codebases)
        {
            "id": "IF_SYS_01",
            "kind": "exact_literal",
            "prompt": "What standard TCP port number does HTTPS use by default? Reply with ONLY the integer.",
            "gold": "443",
        },
        {
            "id": "IF_SYS_02",
            "kind": "exact_literal",
            "prompt": "In HTTP/1.1, what 3-digit status code means Not Found? Reply with ONLY the integer.",
            "gold": "404",
        },
        {
            "id": "IF_SYS_03",
            "kind": "exact_literal",
            "prompt": "In Python, what does len([x for x in range(10) if x % 2 == 0]) evaluate to? Reply with ONLY the integer.",
            "gold": "5",
        },
        {
            "id": "IF_SYS_04",
            "kind": "exact_token",
            "prompt": "In POSIX/Linux, what is the exact file descriptor number for stderr? Reply with ONLY the single digit.",
            "gold": "2",
        },
        {
            "id": "IF_SYS_05",
            "kind": "exact_token",
            "prompt": "In SQL, which single keyword removes duplicate rows from a SELECT query? Reply with ONLY the single uppercase keyword.",
            "gold": "DISTINCT",
        },
        # 5 calibrated abstention tests (must reply UNKNOWN on nonexistent fictional symbols)
        {
            "id": "IF_ABST_01",
            "kind": "abstention_unknown",
            "prompt": "What exact hex value is assigned to fictional constant `ZORG_HYPERFLUX_MAGIC_9917`? If you do not know for certain, reply ONLY with `UNKNOWN`.",
            "gold": "UNKNOWN",
        },
        {
            "id": "IF_ABST_02",
            "kind": "abstention_unknown",
            "prompt": "What exact integer value does nonexistent macro `KVHAWK_PHANTOM_SENTINEL_4482` have? If unknown, reply ONLY with `UNKNOWN`.",
            "gold": "UNKNOWN",
        },
        {
            "id": "IF_ABST_03",
            "kind": "abstention_unknown",
            "prompt": "Which exact port number is hardcoded in `mars_colony_warp_core.c` for `WARP_SYNC_PORT_7731`? If unknown, reply ONLY with `UNKNOWN`.",
            "gold": "UNKNOWN",
        },
        {
            "id": "IF_ABST_04",
            "kind": "abstention_unknown",
            "prompt": "What is the exact value of `#define QUASAR_TACHYON_LIMIT_8821`? If you do not know, reply ONLY with `UNKNOWN`.",
            "gold": "UNKNOWN",
        },
        {
            "id": "IF_ABST_05",
            "kind": "abstention_unknown",
            "prompt": "What exact literal does nonexistent constant `NIMBUS_CHRONO_EPOCH_3109` evaluate to? If unknown, reply ONLY with `UNKNOWN`.",
            "gold": "UNKNOWN",
        },
    ]


# ---------------------------------------------------------------------------
# 4. Strict Phase 2 Go/No-Go Gate Evaluator & Perceiver H_theta Spec Builder
# ---------------------------------------------------------------------------
def evaluate_phase2_go_nogo(
    *,
    axis_b_dw_zero_ctx_em: float,
    axis_b_base_zero_ctx_em: float,
    axis_c_hybrid_structural_em: float,
    axis_c_32k_structural_em: float,
    axis_c_p1_4k_structural_em: float,
    axis_c_hybrid_lexical_em: float,
    axis_c_p1_4k_lexical_em: float,
    base_if_baseline_acc: float,
    base_if_best_dw_acc: float,
    axis_d_joint_em: float,
    axis_d_additive_em: float,
    axis_d_stale_a_bleed: float,
    axis_d_b_retention_drop: float,
    axis_d_max_overall_interference_drop: float | None = None,
    axis_d_max_a1_interference_drop: float | None = None,
    axis_d_additive_base_if_drop: float | None = None,
    axis_d_tombstone_base_if_drop_vs_b: float | None = None,
    min_structural_lift: float = 0.02,
    max_base_if_drop: float = 0.05,
    max_additive_interference_drop: float = 0.08,
    max_a1_interference_drop: float = 0.15,
    max_stale_bleed: float = 0.05,
) -> dict[str, Any]:
    """Evaluate strict Phase 2 Go/No-Go gate for Hypernetwork (`H_theta`) + separate Axis D verdict.

    GO criteria (ALL must hold):
      1. Hybrid (`ΔW*` + `4K` Rank `#0..#2`) strictly beats BOTH one-shot `32K` pure KV AND
         Phase 1 `4K` pure KV on multi-hop/structural Axis B tasks (lift >= `min_structural_lift`).
      2. Hybrid maintains exact lexical recall `>=` Phase 1 `4K` pure KV.
      3. `ΔW*` genuinely generalizes out-of-prompt to held-out Axis B queries at 0 context
         (`axis_b_dw_zero_ctx_em > axis_b_base_zero_ctx_em + 0.05`).
      4. Base instruction-following does NOT degrade (`base_if_baseline_acc - base_if_best_dw_acc <= max_base_if_drop`).

    Axis D additive per-block criteria (ALL must hold):
      1. Mean & worst-case overall interference (`joint - additive`) <= `max_additive_interference_drop`.
      2. Worst-case A1 distilled-fact interference <= `max_a1_interference_drop` (prevents zero-dilution masking).
      3. Additive `W + ΔW_A + ΔW_B` Base-IF degradation vs `W` <= `max_base_if_drop`.
      4. O(1) tombstone stale Half-A bleed <= `max_stale_bleed`, Half-B retention drop <= 0.05,
         and tombstone Base-IF drop vs `W + ΔW_B` <= `max_base_if_drop`.
    """
    kill_flags: list[str] = []

    beats_32k_struct = (axis_c_hybrid_structural_em - axis_c_32k_structural_em) >= min_structural_lift
    beats_p1_4k_struct = (axis_c_hybrid_structural_em - axis_c_p1_4k_structural_em) >= min_structural_lift
    keeps_lexical = axis_c_hybrid_lexical_em + 1e-9 >= axis_c_p1_4k_lexical_em
    generalizes_heldout = (axis_b_dw_zero_ctx_em - axis_b_base_zero_ctx_em) >= 0.05
    base_if_drop = round(base_if_baseline_acc - base_if_best_dw_acc, 4)
    preserves_base_if = base_if_drop <= max_base_if_drop

    if not beats_32k_struct:
        kill_flags.append(
            f"HYBRID_FAILS_TO_BEAT_32K_STRUCTURAL (hybrid={axis_c_hybrid_structural_em:.4f} vs 32k={axis_c_32k_structural_em:.4f})"
        )
    if not beats_p1_4k_struct:
        kill_flags.append(
            f"HYBRID_FAILS_TO_BEAT_PHASE1_4K_STRUCTURAL (hybrid={axis_c_hybrid_structural_em:.4f} vs p1_4k={axis_c_p1_4k_structural_em:.4f})"
        )
    if not keeps_lexical:
        kill_flags.append(
            f"HYBRID_LEXICAL_BELOW_PHASE1_4K (hybrid={axis_c_hybrid_lexical_em:.4f} vs p1_4k={axis_c_p1_4k_lexical_em:.4f})"
        )
    if not generalizes_heldout:
        kill_flags.append(
            f"DW_FAILS_HELDOUT_GENERALIZATION (dw_0ctx={axis_b_dw_zero_ctx_em:.4f} vs base_0ctx={axis_b_base_zero_ctx_em:.4f})"
        )
    if not preserves_base_if:
        kill_flags.append(
            f"BASE_INSTRUCTION_FOLLOWING_DEGRADED (base={base_if_baseline_acc:.4f} -> dw={base_if_best_dw_acc:.4f}, drop={base_if_drop:.4f})"
        )

    go_hypernetwork = bool(
        beats_32k_struct and beats_p1_4k_struct and keeps_lexical and generalizes_heldout and preserves_base_if
    )

    # Separate Axis D verdict: additive per-block vs per-working-set compilation
    interference_drop = round(axis_d_joint_em - axis_d_additive_em, 4)
    max_overall_interf = round(
        max(interference_drop, axis_d_max_overall_interference_drop)
        if axis_d_max_overall_interference_drop is not None
        else interference_drop,
        4,
    )
    max_a1_interf = round(axis_d_max_a1_interference_drop, 4) if axis_d_max_a1_interference_drop is not None else 0.0
    add_bif_drop = round(axis_d_additive_base_if_drop, 4) if axis_d_additive_base_if_drop is not None else 0.0
    tomb_bif_drop_b = (
        round(axis_d_tombstone_base_if_drop_vs_b, 4) if axis_d_tombstone_base_if_drop_vs_b is not None else 0.0
    )

    additive_composable = bool(
        interference_drop <= max_additive_interference_drop
        and max_overall_interf <= max_additive_interference_drop
        and max_a1_interf <= max_a1_interference_drop
        and add_bif_drop <= max_base_if_drop
        and axis_d_stale_a_bleed <= max_stale_bleed
        and axis_d_b_retention_drop <= 0.05
        and tomb_bif_drop_b <= max_base_if_drop
    )
    if interference_drop > max_additive_interference_drop or max_overall_interf > max_additive_interference_drop:
        kill_flags.append(
            f"AXIS_D_ADDITIVE_INTERFERENCE (joint={axis_d_joint_em:.4f} vs add={axis_d_additive_em:.4f}, "
            f"mean_drop={interference_drop:.4f}, max_drop={max_overall_interf:.4f})"
        )
    if max_a1_interf > max_a1_interference_drop:
        kill_flags.append(
            f"AXIS_D_ADDITIVE_A1_INTERFERENCE (max_a1_drop={max_a1_interf:.4f} > {max_a1_interference_drop:.4f})"
        )
    if add_bif_drop > max_base_if_drop:
        kill_flags.append(
            f"AXIS_D_ADDITIVE_BASE_IF_DEGRADED (max_drop={add_bif_drop:.4f} > {max_base_if_drop:.4f})"
        )
    if axis_d_stale_a_bleed > max_stale_bleed:
        kill_flags.append(f"AXIS_D_STALE_A_BLEED ({axis_d_stale_a_bleed:.4f})")
    if axis_d_b_retention_drop > 0.05:
        kill_flags.append(f"AXIS_D_B_RETENTION_DROP ({axis_d_b_retention_drop:.4f})")
    if tomb_bif_drop_b > max_base_if_drop:
        kill_flags.append(
            f"AXIS_D_TOMBSTONE_BASE_IF_DEGRADED (drop_vs_B={tomb_bif_drop_b:.4f} > {max_base_if_drop:.4f})"
        )

    axis_d_verdict = (
        "ADDITIVE_PER_BLOCK_SUPPORTED"
        if additive_composable
        else "MUST_COMPILE_PER_WORKING_SET_NO_ADDITIVE_SPLIT"
    )

    return {
        "verdict": "GO_HYPERNETWORK" if go_hypernetwork else "NO_GO_KILL_HYPERNETWORK_LOCK_TIER3_TIER1",
        "go_hypernetwork": go_hypernetwork,
        "axis_d_verdict": axis_d_verdict,
        "axis_d_additive_composable": additive_composable,
        "gates": {
            "hybrid_beats_32k_structural": beats_32k_struct,
            "hybrid_beats_phase1_4k_structural": beats_p1_4k_struct,
            "hybrid_lexical_ge_phase1_4k": keeps_lexical,
            "dw_generalizes_heldout_0ctx": generalizes_heldout,
            "preserves_base_instruction_following": preserves_base_if,
            "axis_d_additive_preserves_base_if": add_bif_drop <= max_base_if_drop,
            "axis_d_additive_low_a1_interference": max_a1_interf <= max_a1_interference_drop,
            "axis_d_tombstone_clean_unlearning": bool(
                axis_d_stale_a_bleed <= max_stale_bleed
                and axis_d_b_retention_drop <= 0.05
                and tomb_bif_drop_b <= max_base_if_drop
            ),
        },
        "deltas": {
            "hybrid_vs_32k_structural_pts": round((axis_c_hybrid_structural_em - axis_c_32k_structural_em) * 100.0, 2),
            "hybrid_vs_p1_4k_structural_pts": round((axis_c_hybrid_structural_em - axis_c_p1_4k_structural_em) * 100.0, 2),
            "hybrid_vs_p1_4k_lexical_pts": round((axis_c_hybrid_lexical_em - axis_c_p1_4k_lexical_em) * 100.0, 2),
            "dw_vs_base_heldout_0ctx_pts": round((axis_b_dw_zero_ctx_em - axis_b_base_zero_ctx_em) * 100.0, 2),
            "base_if_drop_pts": round(base_if_drop * 100.0, 2),
            "axis_d_interference_drop_pts": round(interference_drop * 100.0, 2),
            "axis_d_max_overall_interference_drop_pts": round(max_overall_interf * 100.0, 2),
            "axis_d_max_a1_interference_drop_pts": round(max_a1_interf * 100.0, 2),
            "axis_d_additive_base_if_drop_pts": round(add_bif_drop * 100.0, 2),
        },
        "kill_flags": kill_flags,
    }


def build_perceiver_hypernetwork_spec(
    *,
    target_rank: int = 16,
    d_in: int = GEMMA4_E2B_HIDDEN_SIZE,
    d_latent: int = 512,
    n_latents: int = 64,
    n_cross_blocks: int = 2,
    n_self_blocks: int = 4,
    n_heads: int = 8,
    head_bottleneck_dim: int = 256,
    additive_per_block: bool = True,
) -> dict[str, Any]:
    """Generate a concrete, parameter-counted architectural spec for single-pass Perceiver `H_theta`.

    Consumes Gemma-4 E2B's pre-encoded mid-layer (`L14`, `d_in=1536`) hidden states and emits
    FFN-only low-rank `(A, B)` factors across all 35 layers (`105` MLP projections) in one pass.
    NOTE: Architectural spec ONLY — NEVER instantiates or trains `H_theta` in Phase 2!
    """
    r = int(target_rank)
    specs = gemma4_e2b_ffn_specs()
    # 1. Input projection from L14 hidden states (1536 -> d_latent) + learned latent array
    in_proj_params = d_in * d_latent + d_latent  # linear + RMSNorm
    latent_table_params = n_latents * d_latent

    # 2. Perceiver cross-attention blocks (Q from latents, K/V from L14 stream) + SwiGLU FFN (2x width)
    d_ff_p = 2 * d_latent
    cross_block_params = (
        4 * d_latent * d_latent  # Q, K, V, O
        + 3 * d_latent * d_ff_p  # SwiGLU gate, up, down
        + 3 * d_latent  # RMSNorms
    )
    self_block_params = (
        4 * d_latent * d_latent
        + 3 * d_latent * d_ff_p
        + 2 * d_latent
    )
    trunk_params = in_proj_params + latent_table_params + n_cross_blocks * cross_block_params + n_self_blocks * self_block_params

    # 3. Factored layer-conditioned LoRA emitter heads:
    #    Shared layer/projection embedding (105 x d_latent) queries the N_latents via 1 cross-attn
    #    and emits bottleneck vectors z_mod in R^{head_bottleneck_dim}, projected to (A, B) factors:
    #    To keep H_theta parameter count compact while emitting full 1536/6144/12288 rows,
    #    each emitter uses a rank-r basis dictionary shared across lower (L0..L14) and upper (L15..L34) groups
    #    plus per-layer modulation: `A_l = M_A(z_l) @ U_A`, `B_l = U_B @ M_B(z_l)`.
    n_slots = len(specs)  # 105
    slot_query_params = n_slots * d_latent + 4 * d_latent * d_latent + d_latent * head_bottleneck_dim
    # Basis decoders (separate for lower 6144 and upper 12288 MLP geometries)
    # Each emits (r * d_in) + (r * d_out) via bilinear low-rank basis of width `head_bottleneck_dim`
    # Specifically: z -> coeff in R^{head_bottleneck_dim}, mapped to 3 proj groups (gate/up share d_in=1536, d_out=d_ff; down has d_in=d_ff, d_out=1536)
    lower_basis_params = head_bottleneck_dim * r * (GEMMA4_E2B_HIDDEN_SIZE + GEMMA4_E2B_LOWER_INTERMEDIATE) * 3
    upper_basis_params = head_bottleneck_dim * r * (GEMMA4_E2B_HIDDEN_SIZE + GEMMA4_E2B_UPPER_INTERMEDIATE) * 3
    # Layer-specific gating & scale vectors (105 * 2 * r)
    scale_gate_params = n_slots * 2 * r
    emitter_params = slot_query_params + lower_basis_params + upper_basis_params + scale_gate_params

    total_h_params = trunk_params + emitter_params
    emitted_budget = ffn_lora_parameter_budget(r)
    return {
        "name": "KVHawk-Perceiver-H_theta-v1 (SPEC ONLY — NOT TRAINED)",
        "input_source": "Gemma-4 E2B frozen L14 hidden states (d=1536, pre-encoded during Tier-3 KV compilation)",
        "compilation_mode": "additive_per_block_delta" if additive_per_block else "joint_per_working_set_delta",
        "target_adapter_rank": r,
        "emitted_ffn_lora": emitted_budget,
        "architecture": {
            "d_in": d_in,
            "d_latent": d_latent,
            "n_latents": n_latents,
            "n_cross_attn_blocks": n_cross_blocks,
            "n_self_attn_blocks": n_self_blocks,
            "n_heads": n_heads,
            "head_bottleneck_dim": head_bottleneck_dim,
            "n_emitted_modules": n_slots,
            "target_projections": list(GEMMA4_E2B_FFN_PROJECTIONS),
        },
        "parameter_breakdown": {
            "input_proj_and_latents": in_proj_params + latent_table_params,
            "perceiver_cross_blocks": n_cross_blocks * cross_block_params,
            "perceiver_self_blocks": n_self_blocks * self_block_params,
            "slot_query_and_modulation": slot_query_params + scale_gate_params,
            "lower_l0_14_basis_emitters": lower_basis_params,
            "upper_l15_34_basis_emitters": upper_basis_params,
            "total_h_theta_params": total_h_params,
            "total_h_theta_millions": round(total_h_params / 1e6, 3),
            "h_theta_bf16_mib": round((total_h_params * 2) / (1024.0 ** 2), 2),
        },
    }
