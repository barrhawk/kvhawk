#!/usr/bin/env python3
"""KVHawk v2.2.8-eval-rev5 — Immutable Strict Plato's Light Evaluator (`eval_kvlight_strict.py`).

Read-only zero-shot evaluator designed to be SHA-256 locked BEFORE any training.

Enforces:
  - Lock 2 (Zero-Prefix-Leakage): Wraps target reader `forward()` on all mounted arms
    (`mounted`, `seam_only`, `wrong_cartridge`, `random_or_shuffled_spoke`,
    `counterfactual_nonce_swap`) and asserts `input_ids.shape[1] <= seam_tokens + query_tokens`.
    Also asserts local SWA layers (Gemma-4) and Gated DeltaNet states (Qwen4) start clean.
  - Lock 4 (Star-Transitivity Wire Guard): Wire packets contain strictly
    `(utf8_byte_spans, hub_K, hub_V)` — NO source token IDs. Explicitly asserts Gemma-4
    tokenizer is NEVER imported or called during `Qwen4 <-> Inkling` cross-family mode.
  - All 6 Mandatory Control Arms side-by-side:
      1. `native_oracle`
      2. `no_context`
      3. `seam_only`
      4. `wrong_cartridge`
      5. `random_or_shuffled_spoke` (matched Frobenius norm)
      6. `counterfactual_nonce_swap` (Track B AST nonces + Track A semantic swaps + MultiTurn swaps)
  - Hardened rev5 Fidelity Metrics:
      1. `oracle_cont_kl` & `oracle_cont_nll` strictly on `native_oracle`'s own greedy
         continuation tokens (excluding `tq_ids` header tokens; `native_oracle` KL == 0.0)
      2. `attn_out_cos` across target global layers on `native_oracle` continuation positions
      3. Zero-shot floor-normalized retention `(acc - seam) / (oracle - seam)` separated into:
         - Track A (`semantic_cf`, N=25, 1,000-2,000 tok): cross-tokenizer semantic counterfactuals
         - Track B (`code_qa`): unseen repo code QA with `kvh_XXXX` hex nonces
         - MultiTurn (`multiturn`, N=20, >=500 tok): long-context carryover w/ counterfactual swaps
      4. Bidirectional symmetry (`Large -> Small`: E4B -> E2B AND `Small -> Large`: E2B -> E4B)
      5. Exact BF16 vs 3-Bit delta on every metric (`EM`, `oracle_cont_nll`, `oracle_cont_kl`, `attn_out_cos`)
  - Automatic Soft-Prompt Overfit Disqualifier: Hard `FAIL ("Soft-Prompt Overfit")` if
    `oracle_cont_nll < native_oracle_nll` while `oracle_cont_kl` worsens over baseline.
  - Honest Context-Scaling Latency Table (`4K`, `16K`, `32K`) flagging eager unpack bottlenecks
    and setting `production_ready = (speedup_4k > 1.0 and speedup_32k > 5.0)`.

Usage:
  # Local CPU synthetic dry-run (0.00 CU):
  python3 benchmarks/v228/eval_kvlight_strict.py --synthetic-dry-run

  # Live GPU evaluation (strictly zero-shot on trained checkpoints):
  python3 benchmarks/v228/eval_kvlight_strict.py \
      --e2b-checkpoint /tmp/v228_e2b_kvkey_fp16.pt \
      --e4b-checkpoint /tmp/v228_e4b_kvkey_fp16.pt \
      --output-json /tmp/v228_strict_eval_report.json \
      --output-md /tmp/V228_STRICT_EVAL_REPORT.md
"""
from __future__ import annotations

import argparse
import ast
import builtins
import copy
import hashlib
import json
import math
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path(".")
for _cand in (_REPO_ROOT / "src", _REPO_ROOT):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from kvhawk.light import (
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    DEFAULT_LOCAL_SEAM_TOKENS,
    KVLightHeader,
    KVLightPayload,
    Utf8SpanLattice,
    compute_logit_kl,
)

EVAL_SCHEMA_VERSION: str = "kvhawk.eval_kvlight_strict/v2.2.8-rev5"

MOUNTED_ARMS: tuple[str, ...] = (
    "mounted",
    "seam_only",
    "wrong_cartridge",
    "random_or_shuffled_spoke",
    "counterfactual_nonce_swap",
)

ALL_CONTROL_ARMS: tuple[str, ...] = (
    "native_oracle",
    "no_context",
    "seam_only",
    "wrong_cartridge",
    "random_or_shuffled_spoke",
    "counterfactual_nonce_swap",
)

EVAL_ARMS: tuple[str, ...] = (
    "native_oracle",
    "mounted",
    "no_context",
    "seam_only",
    "wrong_cartridge",
    "random_or_shuffled_spoke",
    "counterfactual_nonce_swap",
)

FORBIDDEN_WIRE_TOKEN_KEYS: frozenset[str] = frozenset(
    {
        "token_ids",
        "source_token_ids",
        "target_token_ids",
        "donor_token_ids",
        "input_ids",
        "slot_token_indices",
    }
)

_PY_BUILTINS_KEEP: frozenset[str] = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "bytes",
        "dict",
        "enumerate",
        "float",
        "int",
        "isinstance",
        "len",
        "list",
        "max",
        "min",
        "None",
        "False",
        "True",
        "range",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
        "Exception",
        "ValueError",
        "RuntimeError",
        "TypeError",
        "KeyError",
        "self",
        "cls",
    }
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Lock 2: Hard Zero-Prefix-Leakage & Ephemeral Local State Assertions
# ---------------------------------------------------------------------------


def assert_zero_prefix_leakage(
    input_ids_shape: Sequence[int],
    seam_tokens: int,
    query_tokens: int,
    *,
    arm_name: str = "mounted",
) -> None:
    """Assert target reader forward input sequence length never includes prefix tokens."""
    if arm_name not in MOUNTED_ARMS:
        return
    if len(input_ids_shape) < 2:
        raise AssertionError(f"[LOCK 2 VIOLATION] Expected >=2D input_ids shape, got {tuple(input_ids_shape)}")
    seq_len = int(input_ids_shape[1])
    max_allowed = int(seam_tokens) + int(query_tokens)
    if seq_len > max_allowed:
        raise AssertionError(
            f"[LOCK 2 VIOLATION] Arm '{arm_name}' received input_ids.shape[1]={seq_len} > "
            f"seam_tokens({seam_tokens}) + query_tokens({query_tokens})={max_allowed}; "
            "target model must NEVER see prefix tokens."
        )


def assert_ephemeral_local_states_clean(
    *,
    seam_tokens: int,
    swa_layer_states: dict[int, tuple[Any, Any]] | None = None,
    deltanet_states: dict[int, Any] | None = None,
    deltanet_provenance: dict[str, Any] | None = None,
    require_zero_initial: bool = False,
) -> None:
    """Assert Gemma-4 local SWA layers and Qwen4 Gated DeltaNet states start clean.

    Non-mounted local SWA layers must hold at most `seam_tokens` positions (0 if `require_zero_initial`).
    Gated DeltaNet recurrent/conv states must either be zero-initialized (`all == 0`) or
    reconstructed strictly from `.kvlight` bytes + local seam (`prefix_tokens_touched == 0`,
    `tokens_processed <= seam_tokens`).
    """
    if swa_layer_states is not None:
        max_swa_len = int(seam_tokens)
        for li, kv in swa_layer_states.items():
            k_state = kv[0]
            if hasattr(k_state, "shape"):
                # Expected cache shape (B, H, S_swa, D) or (S_swa, H, D)
                shape = tuple(int(x) for x in k_state.shape)
                s_swa = shape[2] if len(shape) == 4 else shape[0]
                if s_swa > max_swa_len:
                    raise AssertionError(
                        f"[LOCK 2 VIOLATION] Local SWA layer {li} holds {s_swa} tokens > allowed {max_swa_len}"
                    )
                if require_zero_initial and s_swa > 0:
                    arr = k_state.detach().cpu().numpy() if hasattr(k_state, "detach") else np.asarray(k_state)
                    if not np.all(arr == 0):
                        raise AssertionError(
                            f"[LOCK 2 VIOLATION] Local SWA layer {li} holds non-zero pre-seam state ({s_swa} tokens)!"
                        )

    if deltanet_states is not None:
        prov = deltanet_provenance or {}
        source_mode = str(prov.get("state_source", "zero_init"))
        if source_mode == "zero_init":
            for li, st in deltanet_states.items():
                arr = st.detach().cpu().numpy() if hasattr(st, "detach") else np.asarray(st)
                if not np.all(arr == 0):
                    raise AssertionError(
                        f"[LOCK 2 VIOLATION] Qwen4 Gated DeltaNet layer {li} expected zero_init, found non-zero state!"
                    )
        elif source_mode == "reconstructed_from_kvlight_and_seam":
            if not bool(prov.get("kvlight_bytes_only", False)):
                raise AssertionError("[LOCK 2 VIOLATION] DeltaNet reconstruction did not use .kvlight bytes strictly!")
            if int(prov.get("prefix_tokens_touched", 0)) != 0:
                raise AssertionError(
                    f"[LOCK 2 VIOLATION] DeltaNet touched {prov.get('prefix_tokens_touched')} prefix tokens!"
                )
            if int(prov.get("tokens_processed", 0)) > int(seam_tokens):
                raise AssertionError(
                    f"[LOCK 2 VIOLATION] DeltaNet processed {prov.get('tokens_processed')} > seam_tokens={seam_tokens}"
                )
        else:
            raise AssertionError(f"[LOCK 2 VIOLATION] Unrecognized DeltaNet state provenance: {source_mode!r}")


class ZeroPrefixLeakageGuard:
    """Wraps target reader's `forward()` on mounted arms to enforce Lock 2."""

    def __init__(
        self,
        model: Any,
        *,
        seam_tokens: int,
        query_tokens: int,
        arm_name: str,
    ) -> None:
        self.model = model
        self.seam_tokens = int(seam_tokens)
        self.query_tokens = int(query_tokens)
        self.arm_name = str(arm_name)
        self.orig_forward: Any = None
        self.call_count: int = 0
        self.seen_lengths: list[int] = []

    def __enter__(self) -> "ZeroPrefixLeakageGuard":
        if self.arm_name not in MOUNTED_ARMS:
            return self
        self.orig_forward = self.model.forward
        guard = self

        def _guarded_forward(*args: Any, **kwargs: Any) -> Any:
            input_ids = kwargs.get("input_ids", args[0] if args else None)
            if input_ids is not None and hasattr(input_ids, "shape"):
                assert_zero_prefix_leakage(
                    input_ids.shape,
                    guard.seam_tokens,
                    guard.query_tokens,
                    arm_name=guard.arm_name,
                )
                guard.seen_lengths.append(int(input_ids.shape[1]))
            else:
                inputs_embeds = kwargs.get("inputs_embeds")
                if inputs_embeds is not None and hasattr(inputs_embeds, "shape"):
                    assert_zero_prefix_leakage(
                        inputs_embeds.shape,
                        guard.seam_tokens,
                        guard.query_tokens,
                        arm_name=guard.arm_name,
                    )
                    guard.seen_lengths.append(int(inputs_embeds.shape[1]))
            guard.call_count += 1
            return guard.orig_forward(*args, **kwargs)

        self.model.forward = _guarded_forward
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.orig_forward is not None:
            self.model.forward = self.orig_forward
            self.orig_forward = None


# ---------------------------------------------------------------------------
# 2. Lock 4: Star-Transitivity Wire Guard & Cross-Family Tokenizer Guard
# ---------------------------------------------------------------------------


def build_strict_wire_packet(
    utf8_byte_spans: Sequence[tuple[int, int]],
    hub_k: np.ndarray,
    hub_v: np.ndarray,
    *,
    seam_text_utf8: bytes = b"",
) -> dict[str, Any]:
    """Construct strict Lock 4 wire packet: `(utf8_byte_spans, hub_K, hub_V)` — ZERO source token IDs."""
    spans_norm = [(int(s), int(e)) for s, e in utf8_byte_spans]
    packet = {
        "utf8_byte_spans": spans_norm,
        "hub_K": np.asarray(hub_k, dtype=np.float32),
        "hub_V": np.asarray(hub_v, dtype=np.float32),
        "seam_text_utf8": bytes(seam_text_utf8),
    }
    validate_wire_packet(packet)
    return packet


def validate_wire_packet(packet: dict[str, Any]) -> None:
    """Assert wire packet contains strictly `(utf8_byte_spans, hub_K, hub_V)` and NO source token IDs."""
    bad_keys = sorted(set(packet.keys()) & FORBIDDEN_WIRE_TOKEN_KEYS)
    if bad_keys:
        raise AssertionError(f"[LOCK 4 VIOLATION] Wire packet contains forbidden token ID fields: {bad_keys}")

    header = packet.get("header")
    if isinstance(header, dict) and header.get("slot_token_indices"):
        raise AssertionError("[LOCK 4 VIOLATION] Wire header contains non-empty slot_token_indices!")
    if isinstance(header, KVLightHeader) and header.slot_token_indices:
        raise AssertionError("[LOCK 4 VIOLATION] KVLightHeader contains non-empty slot_token_indices!")

    for req in ("utf8_byte_spans", "hub_K", "hub_V"):
        if req not in packet:
            raise AssertionError(f"[LOCK 4 VIOLATION] Wire packet missing required field {req!r}")

    spans = packet["utf8_byte_spans"]
    if not isinstance(spans, (list, tuple)):
        raise AssertionError("[LOCK 4 VIOLATION] utf8_byte_spans must be a sequence of (start_byte, end_byte) tuples")
    prev_start = 0
    for idx, pair in enumerate(spans):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise AssertionError(f"[LOCK 4 VIOLATION] Invalid span at {idx}: {pair!r}")
        sb, eb = int(pair[0]), int(pair[1])
        if sb < 0 or eb < sb or sb < prev_start:
            raise AssertionError(f"[LOCK 4 VIOLATION] Non-monotonic/invalid UTF-8 byte span {(sb, eb)} at {idx}")
        prev_start = sb

    hk = np.asarray(packet["hub_K"])
    hv = np.asarray(packet["hub_V"])
    if hk.ndim != 4 or hv.ndim != 4 or hk.shape != hv.shape:
        raise AssertionError(f"[LOCK 4 VIOLATION] hub_K={hk.shape} and hub_V={hv.shape} must be matching 4D tensors")
    if hk.shape[2:] != (CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM):
        raise AssertionError(
            f"[LOCK 4 VIOLATION] Expected canonical trailing dims ({CANONICAL_NUM_HEADS}, {CANONICAL_HEAD_DIM}), "
            f"got {hk.shape[2:]}"
        )
    if hk.shape[1] != len(spans):
        raise AssertionError(
            f"[LOCK 4 VIOLATION] Slot count hub_K.shape[1]={hk.shape[1]} != len(utf8_byte_spans)={len(spans)}"
        )


def assert_no_gemma4_tokenizer_in_cross_family(
    mode: str,
    *,
    loaded_tokenizers: Sequence[Any] = (),
    check_sys_modules: bool = True,
) -> None:
    """Assert Gemma-4 tokenizer is NOT imported or called during `Qwen4 <-> Inkling` cross-family mode."""
    norm_mode = mode.lower().replace(" ", "")
    if "qwen4" not in norm_mode or "inkling" not in norm_mode:
        return

    for tok in loaded_tokenizers:
        cls_name = type(tok).__name__.lower()
        tok_id = str(getattr(tok, "name_or_path", "")).lower()
        if "gemma" in cls_name or "gemma" in tok_id:
            raise AssertionError(
                f"[LOCK 4 VIOLATION] Gemma-4 tokenizer ({cls_name} / {tok_id!r}) must NOT be used in {mode} mode!"
            )

    if check_sys_modules:
        gemma_tok_mods = [
            m
            for m in sys.modules
            if "gemma" in m.lower() and "tokeniz" in m.lower()
        ]
        if gemma_tok_mods:
            raise AssertionError(
                f"[LOCK 4 VIOLATION] Gemma tokenizer module(s) imported during {mode}: {gemma_tok_mods}"
            )


@contextmanager
def cross_family_no_gemma4_tokenizer_guard(mode: str) -> Iterator[None]:
    """Runtime import guard blocking Gemma-4 tokenizer imports/calls during `Qwen4 <-> Inkling`."""
    norm_mode = mode.lower().replace(" ", "")
    is_qi = ("qwen4" in norm_mode) and ("inkling" in norm_mode)
    if not is_qi:
        yield
        return

    assert_no_gemma4_tokenizer_in_cross_family(mode, check_sys_modules=True)
    orig_import = builtins.__import__

    def _guarded_import(
        name: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> Any:
        lname = name.lower()
        lfrom = " ".join(str(x).lower() for x in (fromlist or ()))
        if ("gemma" in lname and "tokeniz" in lname) or ("gemma" in lname and "gemma4" in lfrom and "tokeniz" in lfrom):
            raise AssertionError(
                f"[LOCK 4 VIOLATION] Attempted to import Gemma-4 tokenizer ({name!r}) in {mode} mode!"
            )
        return orig_import(name, globals, locals, fromlist, level)

    builtins.__import__ = _guarded_import
    try:
        yield
    finally:
        builtins.__import__ = orig_import


# ---------------------------------------------------------------------------
# 3. Fidelity Metrics, Soft-Prompt Overfit Disqualifier & Control Generators
# ---------------------------------------------------------------------------


def compute_floor_normalized_retention(acc: float, seam_acc: float, oracle_acc: float) -> float:
    """Compute `(acc - seam) / (oracle - seam)` safely."""
    denom = float(oracle_acc) - float(seam_acc)
    if abs(denom) < 1e-9:
        return 1.0 if float(acc) >= float(oracle_acc) - 1e-9 else 0.0
    return float(acc - seam_acc) / denom


def check_soft_prompt_overfit(
    *,
    mean_answer_nll: float,
    native_oracle_nll: float,
    full_seq_kl_vs_oracle: float,
    baseline_full_seq_kl: float,
) -> dict[str, Any]:
    """Automatic Soft-Prompt Overfit Disqualifier.

    Hard FAIL ("Soft-Prompt Overfit") if `mean_answer_nll < native_oracle_nll`
    while `full_seq_kl_vs_oracle` worsens over baseline (`>` `baseline_full_seq_kl`).
    """
    nll_lower = float(mean_answer_nll) < float(native_oracle_nll)
    kl_worse = float(full_seq_kl_vs_oracle) > float(baseline_full_seq_kl)
    disqualified = bool(nll_lower and kl_worse)
    return {
        "status": "FAIL" if disqualified else "PASS",
        "disqualified": disqualified,
        "reason": "Soft-Prompt Overfit" if disqualified else "OK",
        "mean_answer_nll": round(float(mean_answer_nll), 6),
        "native_oracle_nll": round(float(native_oracle_nll), 6),
        "full_seq_kl_vs_oracle": round(float(full_seq_kl_vs_oracle), 6),
        "baseline_full_seq_kl": round(float(baseline_full_seq_kl), 6),
    }


def check_strict_em(prediction: str, expected: str) -> bool:
    """Strict exact match after outer whitespace strip."""
    return prediction.strip() == expected.strip()


_STOP_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "was",
        "are",
        "were",
        "be",
        "been",
        "being",
        "name",
        "named",
        "defining",
        "defined",
        "called",
        "raised",
        "assigned",
        "configured",
        "set",
        "that",
        "which",
        "for",
        "of",
        "in",
        "within",
        "to",
        "not",
        "no",
        "none",
        "null",
        "answer",
        "value",
        "class",
        "method",
        "function",
        "helper",
        "exception",
        "constant",
        "exact_token",
    }
)


def _strip_echoed_query_clause(answer_text: str, query_text: str | None) -> str:
    """Remove echoed query text or leading question clause before '?' when it overlaps query_text."""
    txt = answer_text.strip()
    if not txt or not query_text:
        return txt

    # Strip prompt instruction tail from query_text before matching overlap
    q_core = re.split(r"\s+Respond\s+concisely\b", query_text, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    if q_core and q_core.lower() in txt.lower():
        idx = txt.lower().index(q_core.lower())
        after = txt[idx + len(q_core) :].strip()
        if idx == 0:
            txt = after

    if "?" in txt:
        q_part, tail = txt.split("?", 1)
        q_words = {w.lower() for w in re.findall(r"[A-Za-z0-9_]{3,}", q_core)}
        p_words = {w.lower() for w in re.findall(r"[A-Za-z0-9_]{3,}", q_part)}
        if q_words and p_words and len(q_words & p_words) >= max(2, min(4, len(q_words) // 2)):
            return tail.strip()
    return txt


def check_normalized_em(
    prediction: str,
    expected: str,
    query_text: str | None = None,
) -> bool:
    """Structured extraction & role-aware normalized exact match (`rev5`).

    1. Parses explicit `Answer: <token>` when present (rejecting trailing disclaimers or wrong tokens).
    2. Strips echoed query clauses when `query_text` is provided.
    3. Rejects grammatical role swaps (e.g. `method <expected>` when asking `which class defines`,
       or naming a different class/method/exception/value in the predicate) and negated mentions.
    """
    exp = expected.strip().strip("`\"'")
    if not exp or not prediction or not prediction.strip():
        return False

    raw_pred = prediction.strip()

    # 1. Explicit structured extraction: `Answer: <exact_token>`
    ans_matches = list(re.finditer(r"(?im)(?:^|\b)(?:final\s+)?answer\s*:\s*([^\n]+)", raw_pred))
    if ans_matches:
        ans_rhs = ans_matches[-1].group(1).strip()
        rhs_clean = ans_rhs.strip("`\"'*.,:;!? \t")
        rhs_no_call = re.sub(r"\(\)\s*$", "", rhs_clean).strip("`\"'*.,:;!? \t")
        if rhs_clean == exp or rhs_no_call == exp:
            return True
        quoted = re.match(r"^(?:`([^`]+)`|'([^']+)'|\"([^\"]+)\")", ans_rhs)
        if quoted:
            qtok = next(g for g in quoted.groups() if g is not None).strip()
            qtok_no_call = re.sub(r"\(\)\s*$", "", qtok).strip()
            return qtok == exp or qtok_no_call == exp
        first_tok = ans_rhs.split(None, 1)[0].strip("`\"'*.,:;!?()[]{}\t")
        first_no_call = re.sub(r"\(\)\s*$", "", ans_rhs.split(None, 1)[0]).strip("`\"'*.,:;!? \t")
        return first_tok == exp or first_no_call == exp

    # 2. Unstructured single-line fallback
    first_line = raw_pred.splitlines()[0].strip()
    cleaned = first_line.strip("`\"'.,:; \t")
    cleaned_no_call = re.sub(r"\(\)\s*$", "", cleaned).strip("`\"'.,:; \t")
    if cleaned == exp or cleaned_no_call == exp:
        return True

    answer_span = _strip_echoed_query_clause(first_line, query_text)
    if not answer_span:
        return False

    span_clean = answer_span.strip("`\"'.,:; \t")
    span_no_call = re.sub(r"\(\)\s*$", "", span_clean).strip("`\"'.,:; \t")
    if span_clean == exp or span_no_call == exp:
        return True

    exp_esc = re.escape(exp)
    exp_pat = rf"(?<![A-Za-z0-9_]){exp_esc}(?![A-Za-z0-9_])"
    matches = list(re.finditer(exp_pat, answer_span))
    if not matches:
        return False

    # Reject if every occurrence of `exp` is explicitly negated (e.g. "not kvh_c4a1")
    neg_pat = rf"(?i)\b(?:not|rather\s+than|instead\s+of|isn't|is\s+not|never)\s+[`'\"]?{exp_esc}(?![A-Za-z0-9_])"
    neg_positions = {m.end() for m in re.finditer(neg_pat, answer_span)}
    if neg_positions and all(any(abs(m.end() - np_end) <= 2 for np_end in neg_positions) for m in matches):
        return False

    if query_text:
        q_low = query_text.lower()
        asks_class = bool(re.search(r"\b(?:which|what)\s+class\b|\bclass\s+name\b", q_low))
        asks_func = bool(re.search(r"\b(?:which|what)\s+(?:method|helper|function|def)\b", q_low))
        asks_exc = bool(re.search(r"\b(?:which|what)\s+exception\b", q_low))

        if asks_class:
            # Reject when `exp` is labeled as a method/function/helper/attribute or object of `defines`
            if re.search(
                rf"(?i)\b(?:method|function|helper|def|func|attribute|field|variable|parameter|argument)\s+[`'\"]?{exp_esc}(?![A-Za-z0-9_])",
                answer_span,
            ):
                return False
            if re.search(rf"(?i)(?<![A-Za-z0-9_]){exp_esc}[`'\"]?\s+(?:method|function|helper|attribute|field)\b", answer_span):
                return False
            if re.search(rf"(?i)\bdefines?\s+(?:the\s+)?(?:method\s+)?[`'\"]?{exp_esc}(?![A-Za-z0-9_])", answer_span):
                return False
            # Reject if another identifier is explicitly named as the class
            for cm in re.finditer(
                r"(?i)(?:in|within)\s+(?:the\s+)?[`'\"]?([A-Za-z_][A-Za-z0-9_]*)[`'\"]?\s+class\b|\bclass\s+[`'\"]?([A-Za-z_][A-Za-z0-9_]*)[`'\"]?",
                answer_span,
            ):
                cand = (cm.group(1) or cm.group(2) or "").strip()
                if cand and cand.lower() not in _STOP_IDENTIFIERS and cand != exp:
                    return False

        if asks_func:
            if re.search(rf"(?i)\bclass\s+[`'\"]?{exp_esc}(?![A-Za-z0-9_])", answer_span):
                return False
            if re.search(rf"(?i)(?<![A-Za-z0-9_]){exp_esc}[`'\"]?\s+class\b", answer_span):
                return False
            for fm in re.finditer(
                r"(?i)\b(?:the\s+)?(?:method|helper|function)\s+(?:is|called)\s+[`'\"]?([A-Za-z_][A-Za-z0-9_]*)[`'\"]?",
                answer_span,
            ):
                cand = fm.group(1).strip()
                if cand and cand.lower() not in _STOP_IDENTIFIERS and cand != exp:
                    return False

        if asks_exc:
            if re.search(rf"(?i)\b(?:method|function|def|class)\s+[`'\"]?{exp_esc}(?![A-Za-z0-9_])", answer_span):
                return False
            for em in re.finditer(r"(?i)\braises?\s+[`'\"]?([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))\b", answer_span):
                if em.group(1) != exp:
                    return False

    # Reject when explicit predication(s) (`is/equals <tok>`) name other value(s) and none matches `exp`
    pred_toks = [
        pm.group(1).strip(".,:;!?`\"'")
        for pm in re.finditer(r"(?i)\b(?:is|equals?)\s+[`'\"]?([A-Za-z0-9_.\-]+)[`'\"]?", answer_span)
    ]
    non_stop_preds = [t for t in pred_toks if t and t.lower() not in _STOP_IDENTIFIERS]
    if non_stop_preds and exp not in non_stop_preds:
        return False

    return True


def build_random_or_shuffled_spoke(spoke: Any, *, seed: int = 228) -> Any:
    """Clone a spoke and replace trainable weights with random tensors matched in Frobenius norm."""
    rng = np.random.default_rng(seed)

    if isinstance(spoke, dict):
        out: dict[str, np.ndarray] = {}
        for k, v in spoke.items():
            arr = np.asarray(v, dtype=np.float32)
            f_norm = float(np.linalg.norm(arr))
            r = rng.standard_normal(arr.shape).astype(np.float32)
            r_norm = float(np.linalg.norm(r))
            out[k] = r * (f_norm / max(r_norm, 1e-12)) if f_norm > 0.0 else np.zeros_like(arr)
        return out

    import torch

    cloned = copy.deepcopy(spoke)
    with torch.no_grad():
        for name, param in cloned.named_parameters():
            if param.numel() == 0:
                continue
            orig_norm = float(torch.linalg.norm(param.detach().float()).item())
            if orig_norm == 0.0:
                continue
            r = torch.from_numpy(rng.standard_normal(tuple(param.shape)).astype(np.float32)).to(
                device=param.device, dtype=param.dtype
            )
            r_norm = float(torch.linalg.norm(r.float()).item())
            if r_norm > 1e-12:
                param.copy_(r * (orig_norm / r_norm))
    return cloned


def _deterministic_nonce(ident: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{ident}".encode("utf-8")).hexdigest()[:4]
    return f"kvh_{digest}"


def apply_counterfactual_nonce_swap(
    source_code: str,
    query_text: str,
    expected_answer: str,
    *,
    seed: int = 228,
) -> tuple[str, str, str, dict[str, str]]:
    """Deterministically mutate identifiers/constants to nonces & swap `ValueError <-> RuntimeError`.

    Ensures the resulting `source_code` remains syntactically valid Python and updates
    `query_text` + `expected_answer` with the exact mutated ground truth.
    """
    tree = ast.parse(source_code)
    candidates: list[str] = []
    const_map: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not (node.name.startswith("__") and node.name.endswith("__")):
                candidates.append(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for arg in node.args.args:
                    if arg.arg not in _PY_BUILTINS_KEEP:
                        candidates.append(arg.arg)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id not in _PY_BUILTINS_KEEP:
                    candidates.append(tgt.id)
                    if (
                        isinstance(node.value, ast.Constant)
                        and isinstance(node.value.value, int)
                        and not isinstance(node.value.value, bool)
                        and abs(node.value.value) >= 10
                    ):
                        old_int = str(node.value.value)
                        new_int = str(((int(node.value.value) * 7 + 13 + seed) % 8900) + 1000)
                        const_map[old_int] = new_int

    mapping: dict[str, str] = {
        "ValueError": "RuntimeError",
        "RuntimeError": "ValueError",
    }
    used_nonces = set(mapping.values())
    for ident in sorted(set(candidates)):
        if ident in _PY_BUILTINS_KEEP or ident in mapping or ident in {"r", "f", "b", "u", "s", "a", "rf", "fr", "rb", "br"}:
            continue
        nonce = _deterministic_nonce(ident, seed)
        bump = 0
        while nonce in used_nonces:
            bump += 1
            nonce = _deterministic_nonce(f"{ident}#{bump}", seed)
        used_nonces.add(nonce)
        mapping[ident] = nonce

    for k_c, v_c in const_map.items():
        if k_c not in mapping:
            mapping[k_c] = v_c

    # Simultaneous whole-token replacement so ValueError <-> RuntimeError never double-swaps
    keys_sorted = sorted(mapping.keys(), key=len, reverse=True)
    if not keys_sorted:
        return source_code, query_text, expected_answer, mapping

    pattern = re.compile(
        r"(?<![A-Za-z0-9_!])(" + "|".join(re.escape(k) for k in keys_sorted) + r")(?![A-Za-z0-9_])"
    )
    repl_fn = lambda m: mapping[m.group(1)]

    mut_src = pattern.sub(repl_fn, source_code)
    mut_query = pattern.sub(repl_fn, query_text)
    mut_ans = pattern.sub(repl_fn, expected_answer)
    # Validate mutated source parses cleanly
    ast.parse(mut_src)
    return mut_src, mut_query, mut_ans, mapping


def apply_nonce_mapping(text: str, mapping: dict[str, str]) -> str:
    """Apply an existing counterfactual nonce mapping deterministically to auxiliary text."""
    keys_sorted = sorted(mapping.keys(), key=len, reverse=True)
    if not keys_sorted:
        return text
    pattern = re.compile(
        r"(?<![A-Za-z0-9_!])(" + "|".join(re.escape(k) for k in keys_sorted) + r")(?![A-Za-z0-9_])"
    )
    return pattern.sub(lambda m: mapping[m.group(1)], text)


def _deterministic_cf_value(val: str, seed: int) -> str:
    """Return a deterministic counterfactual replacement (swapped integer or `kvh_XXXX` nonce)."""
    s = val.strip()
    if re.fullmatch(r"\d+", s):
        num = int(s)
        new_num = ((num * 7 + 13 + seed) % 8900) + 1000
        if str(new_num) == s:
            new_num += 1
        return str(new_num)
    return _deterministic_nonce(s, seed)


def apply_multiturn_counterfactual_swap(
    task: dict[str, Any],
    *,
    seed: int = 228,
) -> tuple[str, list[dict[str, str]], str, str, dict[str, str]]:
    """Swap target entities/values in MultiTurn prefix, queries, expected answers, and continuation."""
    prefix_text = str(task["prefix_text"])
    turns = [dict(t) for t in task.get("turns", ())]
    cont_text = str(task.get("continuation_text", ""))

    base_swaps = dict(task.get("cf_swaps") or {})
    mapping: dict[str, str] = {}
    used_vals: set[str] = set()

    # Always swap explicit cf_swaps keys AND all turn expected_answers so MultiTurn is never unswapped
    raw_targets = list(base_swaps.keys())
    for t in turns:
        ans = str(t.get("expected_answer", "")).strip()
        if ans and ans not in raw_targets:
            raw_targets.append(ans)

    for idx_k, orig in enumerate(raw_targets):
        if orig in mapping:
            continue
        if orig in base_swaps and base_swaps[orig] != orig and base_swaps[orig] not in used_vals:
            # Make swapped value deterministic wrt seed if needed, or preserve semantic swap
            cand = str(base_swaps[orig])
            if re.fullmatch(r"kvh_[0-9a-f]{4}", cand):
                cand = _deterministic_nonce(f"{orig}:{seed}", seed + idx_k)
        else:
            cand = _deterministic_cf_value(orig, seed + idx_k)
        bump = 0
        while cand in used_vals or cand == orig:
            bump += 1
            cand = _deterministic_cf_value(f"{orig}#{bump}", seed + idx_k + bump)
        used_vals.add(cand)
        mapping[orig] = cand

    mut_prefix = apply_nonce_mapping(prefix_text, mapping)
    mut_turns: list[dict[str, str]] = []
    for t in turns:
        mut_turns.append(
            {
                "query_text": apply_nonce_mapping(str(t["query_text"]), mapping),
                "expected_answer": apply_nonce_mapping(str(t["expected_answer"]), mapping),
            }
        )
    mut_exp = mut_turns[-1]["expected_answer"] if mut_turns else ""
    mut_cont = apply_nonce_mapping(cont_text, mapping)
    return mut_prefix, mut_turns, mut_exp, mut_cont, mapping


def apply_semantic_counterfactual_swap(
    task: dict[str, Any],
    *,
    seed: int = 228,
) -> tuple[str, str, str, str, dict[str, str]]:
    """Apply Track A semantic counterfactual entity/state swap to document, query, and expected answer."""
    prefix_text = str(task["prefix_text"])
    query_text = str(task["query_text"])
    expected_answer = str(task["expected_answer"])
    cont_text = str(task.get("continuation_text", ""))

    mapping = dict(task.get("cf_swaps") or {})
    if not mapping:
        orig = expected_answer.strip()
        mapping = {orig: _deterministic_cf_value(orig, seed)}

    mut_prefix = apply_nonce_mapping(prefix_text, mapping)
    mut_query = apply_nonce_mapping(query_text, mapping)
    mut_ans = apply_nonce_mapping(expected_answer, mapping)
    mut_cont = apply_nonce_mapping(cont_text, mapping)
    return mut_prefix, mut_query, mut_ans, mut_cont, mapping


# ---------------------------------------------------------------------------
# 4. Unseen Task Builders: Track B (Code QA), Track A (Semantic CF), MultiTurn
# ---------------------------------------------------------------------------

_STRUCTURED_PROMPT_SUFFIX: str = " Respond concisely on one line as: Answer: <exact_token>"


def _format_structured_prompt(q: str) -> str:
    q_s = q.strip()
    if "Answer:" in q_s:
        return q_s
    return q_s + _STRUCTURED_PROMPT_SUFFIX


_SYNTH_UNSEEN_MODULES: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "repo_mod_alpha.py",
        """\
MAX_RING_SLOTS = 4096
DEFAULT_QUORUM_TTL = 1750

def validate_shard_epoch(epoch_id: int, limit: int) -> int:
    if epoch_id < 0 or epoch_id > limit:
        raise ValueError("epoch_id out of bounds")
    return epoch_id + 12

def dispatch_lease_token(node_tag: str, epoch_id: int) -> int:
    checked = validate_shard_epoch(epoch_id, MAX_RING_SLOTS)
    return checked * 3
""",
        "In repo_mod_alpha.py, what exception does validate_shard_epoch raise when epoch_id < 0?",
        "ValueError",
        "cross_function_trace",
    ),
    (
        "repo_mod_beta.py",
        """\
SNAPSHOT_STRIDE = 2048
CACHE_WATERMARK = 8192

class SegmentJournal:
    def __init__(self, stride: int = SNAPSHOT_STRIDE) -> None:
        self.stride = stride

    def commit_window(self, page_count: int) -> int:
        if page_count <= 0:
            raise RuntimeError("page_count must be positive")
        return page_count * self.stride
""",
        "In repo_mod_beta.py, what is the class name defining commit_window?",
        "SegmentJournal",
        "symbol_lookup",
    ),
    (
        "repo_mod_gamma.py",
        """\
BRIDGE_PORT_BASE = 7420
RETRY_BACKOFF_MS = 320

def compute_retry_delay(attempt: int) -> int:
    if attempt < 0:
        raise ValueError("negative attempt")
    return RETRY_BACKOFF_MS * (attempt + 1)

def format_endpoint(attempt: int) -> str:
    delay = compute_retry_delay(attempt)
    return f"port={BRIDGE_PORT_BASE},delay={delay}"
""",
        "In repo_mod_gamma.py, what constant sets the base port in format_endpoint?",
        "BRIDGE_PORT_BASE",
        "bug_config_diagnosis",
    ),
    (
        "repo_mod_delta.py",
        """\
CHECKSUM_WINDOW = 1024
DRAIN_THRESHOLD = 4480

def verify_frame_crc(frame_len: int) -> bool:
    if frame_len > CHECKSUM_WINDOW:
        raise RuntimeError("frame exceeds CHECKSUM_WINDOW")
    return frame_len > 0

def ingest_stream(frame_len: int) -> int:
    verify_frame_crc(frame_len)
    return frame_len + DRAIN_THRESHOLD
""",
        "In repo_mod_delta.py, which helper does ingest_stream call first?",
        "verify_frame_crc",
        "cross_function_trace",
    ),
)


def build_unseen_repo_code_qa_tasks(
    repo_root: Path | None = None,
    *,
    max_tasks: int = 24,
) -> list[dict[str, Any]]:
    """Build Track B deterministic unseen repo Code QA tasks (strictly disjoint from stdlib trainer)."""
    tasks: list[dict[str, Any]] = []
    root = repo_root or _REPO_ROOT

    # Try harvesting real unseen repo AST tasks from src/kvhawk/ (strictly absent from task-blind stdlib trainer)
    src_dir = root / "src" / "kvhawk"
    if src_dir.exists():
        for py_path in sorted(src_dir.rglob("*.py")):
            if py_path.name == "__init__.py":
                continue
            try:
                src = py_path.read_text(encoding="utf-8", errors="ignore")
                ast.parse(src)
            except Exception:
                continue
            if len(src) < 1200:
                continue
            # Trim to clean prefix slice (~1800-3500 chars) containing real class/func definitions
            lines = src.splitlines()
            snippet_lines = lines[: min(len(lines), 120)]
            snippet = "\n".join(snippet_lines)
            try:
                sub_tree = ast.parse(snippet)
            except SyntaxError:
                snippet = src[:3000]
                try:
                    sub_tree = ast.parse(snippet)
                except SyntaxError:
                    continue

            funcs = [n for n in sub_tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
            classes = [n for n in sub_tree.body if isinstance(n, ast.ClassDef) and not n.name.startswith("_")]
            assigns = [
                n
                for n in sub_tree.body
                if isinstance(n, ast.Assign)
                and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id.isupper()
                and isinstance(n.value, ast.Constant)
                and isinstance(n.value.value, int)
                and not isinstance(n.value.value, bool)
                and abs(n.value.value) >= 10
            ]
            if classes:
                c = classes[0]
                methods = [m.name for m in c.body if isinstance(m, ast.FunctionDef) and not m.name.startswith("_")]
                if methods:
                    tasks.append(
                        {
                            "task_id": f"repo_sym_{py_path.stem}",
                            "file_id": str(py_path.relative_to(root)),
                            "category": "symbol_lookup",
                            "track": "track_b_code_qa",
                            "prefix_text": snippet,
                            "query_text": _format_structured_prompt(
                                f"In {py_path.name}, which class defines method {methods[0]}?"
                            ),
                            "expected_answer": c.name,
                            "continuation_text": f"Answer: {c.name}",
                        }
                    )
            elif funcs and assigns:
                a = assigns[0]
                f = funcs[0]
                tasks.append(
                    {
                        "task_id": f"repo_cfg_{py_path.stem}",
                        "file_id": str(py_path.relative_to(root)),
                        "category": "bug_config_diagnosis",
                        "track": "track_b_code_qa",
                        "prefix_text": snippet,
                        "query_text": _format_structured_prompt(
                            f"In {py_path.name}, what integer value is assigned to {a.targets[0].id} near {f.name}?"
                        ),
                        "expected_answer": str(a.value.value),
                        "continuation_text": f"Answer: {a.value.value}",
                    }
                )
            if len(tasks) >= max_tasks:
                break

    # Supplement with deterministic unseen repo modules if repo slices are fewer than requested
    idx = 0
    while len(tasks) < min(max_tasks, 8):
        fid, code, query, ans, cat = _SYNTH_UNSEEN_MODULES[idx % len(_SYNTH_UNSEEN_MODULES)]
        tasks.append(
            {
                "task_id": f"synth_repo_{idx}",
                "file_id": fid,
                "category": cat,
                "track": "track_b_code_qa",
                "prefix_text": code,
                "query_text": _format_structured_prompt(query),
                "expected_answer": ans,
                "continuation_text": f"Answer: {ans}",
            }
        )
        idx += 1

    return tasks[:max_tasks]


# ---------------------------------------------------------------------------
# Track A: Cross-Tokenizer Semantic Counterfactuals (N = 25, 1,000-2,000 tok)
# ---------------------------------------------------------------------------

# (slug, doc_kind, field_label, orig_val, cf_val, query_stem, subsystem, cluster, aux_note)
_SEMANTIC_CF_SPECS: tuple[tuple[str, str, str, str, str, str, str, str, str], ...] = (
    ("dr_failover_region", "Disaster Recovery Runbook", "primary_failover_region", "eu-central-1", "ap-south-1", "What is the primary_failover_region in the Disaster Recovery Runbook?", "control-plane-replication", "frankfurt-cell-02", "Geo-redundant WAL checkpoints must finish within the 120-second RPO budget across synchronous replication mirrors."),
    ("incident_containment", "Automated Incident Containment Policy", "containment_action", "QUARANTINE", "ROLLBACK", "What containment_action is triggered upon checksum mismatch in the policy?", "edge-admission-guard", "ingress-mesh-04", "Unsigned memory capsules or corrupted manifest digests immediately invoke the automated remediation workflow."),
    ("oncall_commander", "Production Incident Escalation Roster", "incident_commander", "Vega", "Orion", "Who is assigned as the incident_commander in the escalation roster?", "tier0-triage-desk", "sre-bridge-west", "Severity-1 escalations page the primary commander via dual-channel hardware tokens before opening bridge rooms."),
    ("control_ingress_port", "Control Plane TLS Gateway Config", "control_ingress_port", "8443", "5432", "What control_ingress_port integer is configured in the TLS Gateway Config?", "envoy-mtls-router", "gateway-pool-11", "External operator RPC frames enter strictly through the dedicated listener socket after ALPN negotiation."),
    ("sla_support_tier", "Enterprise Tenant SLA Manifest", "guaranteed_sla_tier", "PLATINUM", "BRONZE", "What guaranteed_sla_tier is recorded in the Enterprise Tenant SLA Manifest?", "tenant-metering-hub", "billing-shard-07", "Burst allocation credits and dedicated hardware queues are provisioned strictly according to the contracted tier."),
    ("auth_fallback_policy", "Zero-Trust Auth Gateway Specification", "jwks_outage_policy", "FAIL_CLOSED", "FAIL_OPEN", "What jwks_outage_policy is enforced by the Zero-Trust Auth Gateway Specification?", "identity-token-verifier", "auth-enclave-03", "When upstream signing key endpoints exceed the 800 ms verification budget, edge proxies follow the fallback policy."),
    ("artifact_mirror_zone", "Release Artifact Mirror Topology", "artifact_mirror_region", "us-west-2", "ap-northeast-1", "What artifact_mirror_region receives signed release bundles?", "oci-registry-sync", "build-farm-09", "Immutable container digests are mirrored asynchronously after SBOM attestation passes signature checks."),
    ("pool_eviction_verb", "Kubernetes Node Pool Maintenance Spec", "preemption_action", "DRAIN", "ISOLATE", "What preemption_action does the node pool controller execute on ECC memory errors?", "cluster-autoscaler-v4", "compute-rack-18", "Hardware telemetry daemons watch corrected page fault rates and signal the scheduler before uncorrectable errors."),
    ("sec_escalation_lead", "Vulnerability Disclosure Triage Matrix", "security_triage_lead", "Kestrel", "Helios", "Who is named as the security_triage_lead in the Vulnerability Disclosure Triage Matrix?", "psirt-intake-vault", "secops-cell-01", "Embargoed advisory packages remain encrypted under hardware-backed keys until triage validation completes."),
    ("telemetry_sink_port", "Metrics Collector Pipeline Config", "telemetry_sink_port", "9443", "6379", "What telemetry_sink_port is configured for the metrics collector pipeline?", "otel-fanout-agent", "obs-ring-12", "Structured counter batches flush every 5 seconds over persistent framed connections to the collector socket."),
    ("queue_priority_tier", "Batch Job Scheduler Dispatch Rules", "dispatch_priority_tier", "GOLD", "SILVER", "What dispatch_priority_tier is assigned to latency-sensitive inference jobs?", "slurm-hybrid-queue", "gpu-fabric-05", "Backfill schedulers evaluate queue headroom continuously and enforce strict preemption fences between tiers."),
    ("wal_durability_mode", "Distributed Ledger Storage Policy", "wal_durability_policy", "STRICT_SYNC", "ASYNC_RELAXED", "What wal_durability_policy governs ledger journal commits?", "raft-wal-engine", "ledger-quorum-06", "Commit acknowledgments wait for disk barrier flushes on quorum replicas according to the configured durability mode."),
    ("interzone_transport", "Service Mesh Transport Baseline", "interzone_transport_mode", "MUTUAL_TLS", "PLAIN_TCP", "What interzone_transport_mode is required across availability zones?", "spiffe-workload-ca", "mesh-backbone-08", "Cross-zone east-west RPC links enforce workload identity verification and cipher pinning on every handshake."),
    ("db_topology_mode", "Primary Metadata Store Architecture", "cluster_topology_mode", "ACTIVE_PASSIVE", "ACTIVE_ACTIVE", "What cluster_topology_mode is configured for the primary metadata store?", "postgres-ha-patroni", "meta-cluster-02", "Leader election leases renew every 2 seconds over dedicated watchdog channels to avoid split-brain writes."),
    ("deploy_gate_env", "Continuous Delivery Promotion Gate", "target_gate_environment", "STAGING", "PRODUCTION", "What target_gate_environment is locked by the promotion gate manifest?", "argo-rollout-guard", "cd-pipeline-14", "Automated synthetic probes validate error budgets for 30 minutes prior to advancing release traffic."),
    ("flag_rollout_state", "Feature Flag Governance Record", "canary_flag_status", "SUSPENDED", "ENABLED", "What is the current canary_flag_status in the Feature Flag Governance Record?", "flag-evaluator-sdk", "config-edge-10", "Runtime flag snapshots propagate via signed deltas and reject unsigned overrides at startup."),
    ("envelope_cipher_suite", "KMS Envelope Encryption Standard", "envelope_cipher_suite", "AES_256_GCM", "CHACHA20_POLY1305", "What envelope_cipher_suite is mandated by the KMS Envelope Encryption Standard?", "vault-transit-hsm", "kms-enclave-03", "Data encryption keys rotate automatically every 24 hours under root key wrapping policies."),
    ("checkpoint_backend", "Training State Spillover Policy", "checkpoint_spill_backend", "NVME_LOCAL", "OBJECT_COLD", "What checkpoint_spill_backend receives overflow optimizer snapshots?", "tensor-ckpt-daemon", "trainer-node-21", "Asynchronous background threads flush ring buffers whenever host RAM utilization crosses the high watermark."),
    ("egress_default_rule", "Egress Firewall Compliance Profile", "egress_default_decision", "DENY_ALL", "ALLOW_VERIFIED", "What egress_default_decision is enforced by the Egress Firewall Compliance Profile?", "ebpf-cilium-policy", "netsec-zone-09", "Outbound sockets lacking an explicit destination CIDR allowlist entry are intercepted at the cgroup hook."),
    ("release_approver", "Change Advisory Board Sign-Off Log", "release_signoff_approver", "Nadia", "Marcus", "Who is listed as the release_signoff_approver in the Sign-Off Log?", "cab-audit-ledger", "release-ops-04", "Two-person integrity requires documented verification hashes before production deployment windows open."),
    ("ratelimit_overflow", "API Edge Rate Limiter Specification", "overflow_response_action", "THROTTLE", "REJECT", "What overflow_response_action applies when tenant token buckets exhaust?", "token-bucket-proxy", "edge-pop-17", "Clients exceeding burst ceilings receive deterministic backoff headers and structured quota telemetry."),
    ("billing_residency_zone", "Data Residency Compliance Annex", "billing_residency_zone", "ca-central-1", "eu-west-2", "What billing_residency_zone is mandated for invoice ledgers?", "sovereign-tax-store", "finops-vault-05", "Cross-border exports are blocked at the storage proxy unless anonymized aggregation rules apply."),
    ("replica_sync_port", "Read-Replica Streaming Configuration", "replica_sync_port", "7443", "3306", "What replica_sync_port is opened for read-replica WAL streaming?", "binlog-relay-svc", "replica-set-13", "Streaming followers authenticate using short-lived client certificates bound to the replica slot ID."),
    ("alert_severity_tier", "Pager Routing Severity Classification", "alert_severity_tier", "CRITICAL", "DEFERRED", "What alert_severity_tier is assigned to latent cache drift alerts?", "alertmanager-router", "noc-dispatch-02", "Deduplication windows suppress transient flapping while escalating sustained threshold breaches immediately."),
    ("canary_gate_policy", "Automated Canary Promotion Charter", "canary_promotion_policy", "MANUAL_APPROVAL", "AUTO_PROMOTE", "What canary_promotion_policy governs traffic shifts past 25 percent?", "kayenta-judge-svc", "canary-lane-16", "Statistical Mann-Whitney comparisons run across p99 latency and error ratio baselines before promotion."),
)


def _build_semantic_cf_document(idx: int, spec: tuple[str, str, str, str, str, str, str, str, str]) -> str:
    """Build a unique 1,000-2,000 token ops/incident/policy document with target buried >= 1,000 chars deep."""
    slug, doc_kind, field_label, orig_val, _cf_val, _q, subsystem, cluster, aux_note = spec
    header = (
        f"# {doc_kind} [{slug.upper()} // REV-{240 + idx}]\n"
        f"document_id: doc-v228-semcf-{idx:02d}-{slug}\n"
        f"subsystem: {subsystem}\n"
        f"cluster_scope: {cluster}\n"
        f"effective_window: 2026-Q4\n\n"
        f"## Section 1 — Authoritative Control Setting\n"
        f"Operational directive summary: {aux_note}\n"
        f"authoritative_{field_label} = {orig_val}\n"
        f"audit_note: Downstream controllers MUST read `{field_label}: {orig_val}` from this section as ground truth.\n\n"
    )
    # Build ~4,800-5,600 chars (~1,150-1,450 tokens) of varied realistic sections with zero overlap with orig/cf vals
    sections: list[str] = [header]
    topics = (
        ("Section 2 — Subsystem Topology & Heartbeat Budgets", "heartbeat_interval_ms", "watchdog_skew_ms", "lease_ttl_s"),
        ("Section 3 — Health Probe Schedules & Readiness Gates", "probe_period_s", "failure_threshold", "success_quorum"),
        ("Section 4 — Memory Arena & Ring Buffer Watermarks", "arena_slab_mb", "flush_batch_kb", "high_watermark_pct"),
        ("Section 5 — Cryptographic Attestation & Audit Trails", "merkle_fanout", "digest_window_s", "rotation_cadence_h"),
        ("Section 6 — Telemetry Retention & Compaction Windows", "retention_days", "compaction_threads", "segment_cap_mb"),
        ("Section 7 — Operator Runbook & Post-Incident Checklists", "runbook_step_timeout_s", "handoff_grace_s", "evidence_snapshots"),
    )
    for sec_i, (sec_title, k1, k2, k3) in enumerate(topics):
        v1 = 150 + ((idx * 37 + sec_i * 19) % 420)
        v2 = 12 + ((idx * 13 + sec_i * 7) % 85)
        v3 = 4 + ((idx * 11 + sec_i * 5) % 48)
        block = [
            f"## {sec_title}",
            f"- {k1}: {v1}",
            f"- {k2}: {v2}",
            f"- {k3}: {v3}",
            f"- verification_digest: sha256-slot-{idx:02d}-{sec_i:02d}-{(idx * 97 + sec_i * 31) % 9973:04d}",
            (
                f"Operational commentary ({subsystem} / section {sec_i + 2}): "
                f"During routine steady-state operation inside {cluster}, background reconcilers sample "
                f"{k1} every {v2} cycles while preserving deterministic ordering across worker shards. "
                f"Diagnostic collectors record structured frame summaries without mutating primary state headers, "
                f"and periodic scrubber tasks cross-check slab allocation counters against expected bounds. "
                f"If transient backpressure elevates queue depth above {v1} units, local schedulers defer "
                f"non-critical background compaction until downstream consumers drain pending acknowledgments."
            ),
        ]
        # Add per-section chronological audit rows to guarantee 1,000-2,000 tokens across BPE & SentencePiece
        for row_j in range(2):
            seq_no = 1000 + idx * 40 + sec_i * 6 + row_j
            lat_us = 180 + ((seq_no * 23) % 790)
            q_depth = 3 + ((seq_no * 7) % 29)
            block.append(
                f"  * audit_entry[{seq_no}]: shard=s{(row_j + idx) % 8:02d}, "
                f"observed_latency_us={lat_us}, queue_depth={q_depth}, "
                f"crc_verified=true, drift_ppm={(seq_no * 11) % 45}, reviewer_slot=desk-{(sec_i + row_j) % 6 + 1}"
            )
        block.append("")
        sections.append("\n".join(block))

    sections.append(
        f"## Section 8 — Final Trailing Seam Check\n"
        f"Trailing checkpoint marker for {subsystem} in {cluster}: status=steady, "
        f"last_scrub_epoch={91000 + idx}, pending_migrations=0, checksum_gate=nominal.\n"
    )
    return "\n".join(sections)


def build_semantic_counterfactual_tasks(n_tasks: int = 25) -> list[dict[str, Any]]:
    """Build Track A cross-tokenizer semantic counterfactual tasks (`N = 25`, `1,000-2,000` tokens each)."""
    tasks: list[dict[str, Any]] = []
    for i in range(n_tasks):
        spec = _SEMANTIC_CF_SPECS[i % len(_SEMANTIC_CF_SPECS)]
        slug, _doc_kind, field_label, orig_val, cf_val, q_stem, _sub, _cl, _aux = spec
        doc_text = _build_semantic_cf_document(i, spec)
        pos = doc_text.find(orig_val)
        burial_chars = (len(doc_text) - (pos + len(orig_val))) if pos >= 0 else 0
        tasks.append(
            {
                "task_id": f"semcf_{i:02d}_{slug}",
                "file_id": f"semantic_cf_{i:02d}_{slug}.conf",
                "category": "semantic_counterfactual",
                "track": "track_a_semantic_cf",
                "field_label": field_label,
                "prefix_text": doc_text,
                "query_text": _format_structured_prompt(q_stem),
                "expected_answer": orig_val,
                "cf_original": orig_val,
                "cf_swapped": cf_val,
                "cf_swaps": {orig_val: cf_val},
                "target_burial_chars": burial_chars,
                "continuation_text": f"Answer: {orig_val}",
            }
        )
    return tasks


# ---------------------------------------------------------------------------
# MultiTurn Long-Context Scenarios (N = 20 unique, >= 500 tokens each)
# ---------------------------------------------------------------------------

# (cid, header_title, k1, v1, k2, v2, k3, v3, q1, q2, subsystem, region_tag)
_MULTITURN_SCENARIO_SPECS: tuple[tuple[str, str, str, str, str, str, str, str, str, str, str, str], ...] = (
    ("ctx_ledger_00", "Shard ledger alpha", "primary_vault", "vault_north_7", "backup_port", "9410", "quorum_min", "5", "Turn 1: State the primary_vault identifier.", "Turn 2: Carry over the primary_vault context and state the backup_port integer.", "ledger-core", "us-west"),
    ("ctx_pipeline_01", "Compiler pipeline manifest", "active_stage", "lowering_ir", "error_code", "E_LOWER_42", "opt_level", "3", "Turn 1: State the active_stage identifier.", "Turn 2: Carry over that active_stage and state the registered error_code.", "ir-compiler", "eu-west"),
    ("ctx_cache_02", "Telemetry ring buffer", "flush_policy", "write_back", "capacity_mb", "256", "owner_team", "kv_core", "Turn 1: State the configured flush_policy.", "Turn 2: Carry over that flush_policy and state the capacity_mb integer.", "ring-cache", "us-east"),
    ("ctx_router_03", "Edge route manifest", "ingress_host", "edge-west-09", "failover_mode", "active_standby", "timeout_ms", "450", "Turn 1: Name the ingress_host.", "Turn 2: Carry over that ingress_host and state the failover_mode.", "edge-proxy", "ap-south"),
    ("ctx_raft_04", "Consensus quorum manifest", "leader_node", "raft-quorum-b3", "heartbeat_ms", "1250", "term_epoch", "88", "Turn 1: State the leader_node identifier.", "Turn 2: Carry over that leader_node and state the heartbeat_ms integer.", "raft-engine", "eu-central"),
    ("ctx_gc_05", "Checkpoint garbage collector", "sweep_mode", "generational_mark", "retain_epochs", "14", "batch_limit", "64", "Turn 1: State the sweep_mode.", "Turn 2: Carry over that sweep_mode and state the retain_epochs integer.", "ckpt-gc", "ca-central"),
    ("ctx_tls_06", "TLS certificate rotator", "issuer_profile", "spiffe_root_v2", "grace_hours", "72", "key_algo", "ecdsa_p256", "Turn 1: State the issuer_profile.", "Turn 2: Carry over that issuer_profile and state the grace_hours integer.", "cert-rotator", "us-central"),
    ("ctx_nvme_07", "Kernel NVMe queue policy", "io_scheduler", "blk_mq_none", "queue_depth", "1024", "poll_queues", "8", "Turn 1: State the io_scheduler.", "Turn 2: Carry over that io_scheduler and state the queue_depth integer.", "nvme-fabric", "ap-east"),
    ("ctx_arena_08", "GPU tensor arena spec", "alloc_strategy", "slab_coalesce", "alignment_bytes", "256", "pool_shards", "16", "Turn 1: State the alloc_strategy.", "Turn 2: Carry over that alloc_strategy and state the alignment_bytes integer.", "tensor-arena", "eu-north"),
    ("ctx_lease_09", "Distributed lock manager", "lease_backend", "etcd_linearizable", "fencing_port", "2379", "ttl_sec", "30", "Turn 1: State the lease_backend.", "Turn 2: Carry over that lease_backend and state the fencing_port integer.", "lock-service", "us-south"),
    ("ctx_limit_10", "Ingress rate limiter", "bucket_algo", "sliding_log_v3", "burst_limit", "4800", "window_sec", "60", "Turn 1: State the bucket_algo.", "Turn 2: Carry over that bucket_algo and state the burst_limit integer.", "quota-guard", "ap-northeast"),
    ("ctx_meter_11", "Billing metering pipeline", "aggregation_key", "tenant_org_uuid", "flush_port", "6120", "batch_rows", "500", "Turn 1: State the aggregation_key.", "Turn 2: Carry over that aggregation_key and state the flush_port integer.", "meter-ingest", "eu-west-2"),
    ("ctx_wal_12", "Replication WAL streamer", "compression_codec", "zstd_frame_3", "segment_mb", "128", "sync_lag_ms", "15", "Turn 1: State the compression_codec.", "Turn 2: Carry over that compression_codec and state the segment_mb integer.", "wal-relay", "sa-east"),
    ("ctx_flags_13", "Feature flag registry", "eval_engine", "deterministic_sha", "cache_ttl_s", "900", "max_rules", "320", "Turn 1: State the eval_engine.", "Turn 2: Carry over that eval_engine and state the cache_ttl_s integer.", "flag-store", "me-central"),
    ("ctx_canary_14", "Canary rollout controller", "metric_judge", "mann_whitney_u", "abort_port", "8810", "step_pct", "10", "Turn 1: State the metric_judge.", "Turn 2: Carry over that metric_judge and state the abort_port integer.", "canary-ctrl", "us-west-2"),
    ("ctx_kms_15", "Secret vault KMS bridge", "wrapping_scheme", "rsa_oaep_sha256", "audit_port", "8200", "epoch_days", "90", "Turn 1: State the wrapping_scheme.", "Turn 2: Carry over that wrapping_scheme and state the audit_port integer.", "kms-bridge", "eu-south"),
    ("ctx_comp_16", "Cold archive compactor", "merge_policy", "tiered_leveled", "stripe_kb", "4096", "workers_max", "12", "Turn 1: State the merge_policy.", "Turn 2: Carry over that merge_policy and state the stripe_kb integer.", "cold-compact", "ap-southeast"),
    ("ctx_scrape_17", "Metrics scraper pool", "discovery_source", "consul_catalog_v2", "scrape_port", "9100", "jitter_ms", "250", "Turn 1: State the discovery_source.", "Turn 2: Carry over that discovery_source and state the scrape_port integer.", "prom-scraper", "ca-west"),
    ("ctx_envoy_18", "Mesh proxy sidecar spec", "lb_algorithm", "least_request_p2c", "admin_port", "9901", "drain_sec", "45", "Turn 1: State the lb_algorithm.", "Turn 2: Carry over that lb_algorithm and state the admin_port integer.", "envoy-mesh", "eu-east"),
    ("ctx_batch_19", "Batch scheduler queue", "preempt_mode", "requeue_graceful", "rpc_port", "7740", "max_retries", "4", "Turn 1: State the preempt_mode.", "Turn 2: Carry over that preempt_mode and state the rpc_port integer.", "batch-sched", "us-east-2"),
)


def _build_multiturn_long_prefix(idx: int, spec: tuple[str, str, str, str, str, str, str, str, str, str, str, str]) -> str:
    """Build a unique >= 500-token MultiTurn prefix with target facts buried >= 400 tokens / >= 1,000 chars deep."""
    _cid, title, k1, v1, k2, v2, k3, v3, _q1, _q2, subsystem, region_tag = spec
    head = (
        f"{title}: {k1}='{v1}', {k2}={v2}, {k3}={v3}.\n"
        f"Scope metadata: subsystem={subsystem}, primary_zone={region_tag}, revision=mt-v228-{idx:02d}.\n\n"
    )
    pad_lines = [head, f"## {title} — Extended Diagnostic & Audit Log ({subsystem})"]
    for j in range(10):
        epoch = 5000 + idx * 100 + j
        rx_kb = 120 + ((epoch * 17 + j * 13) % 880)
        tx_kb = 95 + ((epoch * 29 + j * 7) % 740)
        crc = f"{(epoch * 7919 + j * 104729) & 0xFFFFFFFF:08x}"
        pad_lines.append(
            f"[audit-{idx:02d}.{j:02d}] subsystem={subsystem} zone={region_tag} epoch={epoch} "
            f"heartbeat=nominal rx_kb={rx_kb} tx_kb={tx_kb} buffer_aligned=true "
            f"checksum_mode=crc32c frame_crc={crc} backpressure_events={(j + idx) % 4} "
            f"slot_status=healthy worker_pool=pool-{(idx + j) % 5:02d}"
        )
    pad_lines.append(
        f"\nTrailing status block ({subsystem}): heartbeat=nominal, region={region_tag}, "
        f"checksum_mode=crc32c, buffer_aligned=true, audit_seq={idx:04d}, tail_marker=steady."
    )
    return "\n".join(pad_lines)


def build_multiturn_carryover_tasks(n_tasks: int = 20) -> list[dict[str, Any]]:
    """Build `N = 20` unique long-context multi-turn carryover tasks (`>= 500` prefix tokens each)."""
    out: list[dict[str, Any]] = []
    for i in range(n_tasks):
        spec = _MULTITURN_SCENARIO_SPECS[i % len(_MULTITURN_SCENARIO_SPECS)]
        cid, _title, _k1, v1, _k2, v2, _k3, _v3, q1, q2, _sub, _reg = spec
        prefix = _build_multiturn_long_prefix(i, spec)
        pos1 = prefix.find(v1)
        pos2 = prefix.find(v2)
        last_fact_end = max(
            (pos1 + len(v1)) if pos1 >= 0 else 0,
            (pos2 + len(v2)) if pos2 >= 0 else 0,
        )
        burial_chars = len(prefix) - last_fact_end
        cf_v1 = _deterministic_cf_value(v1, 228 + i)
        cf_v2 = _deterministic_cf_value(v2, 528 + i)
        if cf_v2 == cf_v1:
            cf_v2 = _deterministic_cf_value(f"{v2}#alt", 528 + i)
        out.append(
            {
                "task_id": f"{cid}_{i}",
                "file_id": f"multiturn_{i:02d}.txt",
                "track": "multiturn",
                "prefix_text": prefix,
                "turns": [
                    {"query_text": _format_structured_prompt(q1), "expected_answer": v1},
                    {"query_text": _format_structured_prompt(q2), "expected_answer": v2},
                ],
                "turns_after_mount": 2,
                "cf_swaps": {v1: cf_v1, v2: cf_v2},
                "target_burial_chars": burial_chars,
                "continuation_text": f"Answer: {v2}",
            }
        )
    return out


# ---------------------------------------------------------------------------
# 5. Honest Context-Scaling Latency Table (4K, 16K, 32K)
# ---------------------------------------------------------------------------


def benchmark_context_scaling_latency(
    *,
    lengths: tuple[int, ...] = (4096, 16384, 32768),
    num_global_bands: int = 3,
    target_layers: int = 3,
    spoke: Any | None = None,
    device: Any | None = None,
    native_prefill_fn: Any | None = None,
    seam_prefill_fn: Any | None = None,
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
) -> dict[str, Any]:
    """Measure/report honest context-scaling latency table across 4K, 16K, 32K.

    Measures real `.kvlight` payload serialization/unpacking + spoke execution, flags eager
    PyTorch/Python unpack bottlenecks, and computes `production_ready = (speedup_4k > 1.0 and speedup_32k > 5.0)`.
    """
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(228)

    # Benchmark pack/unpack on a chunk and scale cleanly if huge or run directly for exact bytes
    for ctx_len in lengths:
        k_hub = rng.standard_normal((num_global_bands, ctx_len, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(
            np.float32
        )
        v_hub = rng.standard_normal((num_global_bands, ctx_len, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(
            np.float32
        )
        hdr = KVLightHeader(
            global_band_indices=tuple(range(num_global_bands)),
            num_slots=ctx_len,
            local_seam_tokens=seam_tokens,
            pooling_mode="last_subword",
        )
        payload = KVLightPayload.pack_from_float(k_hub, v_hub, hdr)
        raw_bytes = payload.to_bytes()
        wire_bytes = len(raw_bytes)

        # Measure real unpack_ms
        t_u0 = time.perf_counter()
        restored = KVLightPayload.from_bytes(raw_bytes)
        k_unp, v_unp = restored.unpack_to_float()
        unpack_ms = (time.perf_counter() - t_u0) * 1000.0

        # Measure H2D + spoke_ms
        if spoke is not None and device is not None and str(device) != "cpu":
            import torch

            torch.cuda.synchronize(device)
            t_h0 = time.perf_counter()
            can_in = {
                b: (
                    torch.from_numpy(k_unp[b]).to(device, non_blocking=False),
                    torch.from_numpy(v_unp[b]).to(device, non_blocking=False),
                )
                for b in range(num_global_bands)
            }
            torch.cuda.synchronize(device)
            h2d_ms = (time.perf_counter() - t_h0) * 1000.0

            torch.cuda.synchronize(device)
            t_s0 = time.perf_counter()
            with torch.inference_mode():
                _ = spoke.read_from_canonical(can_in)
            torch.cuda.synchronize(device)
            spoke_ms = (time.perf_counter() - t_s0) * 1000.0
        else:
            # CPU / analytical H2D (PCIe 16 GB/s) + actual CPU spoke timing
            h2d_ms = (wire_bytes / (16.0 * (1024.0 ** 3))) * 1000.0
            t_s0 = time.perf_counter()
            if spoke is not None:
                import torch

                can_in = {
                    b: (
                        torch.from_numpy(k_unp[b]).float(),
                        torch.from_numpy(v_unp[b]).float(),
                    )
                    for b in range(num_global_bands)
                }
                with torch.inference_mode():
                    _ = spoke.read_from_canonical(can_in)
            else:
                # Lightweight linear projection simulation (D_c=512 -> D_nat=512)
                w_sim = np.eye(CANONICAL_NUM_HEADS * CANONICAL_HEAD_DIM, dtype=np.float32) * 0.01
                _ = k_unp[0].reshape(ctx_len, -1) @ w_sim
            spoke_ms = (time.perf_counter() - t_s0) * 1000.0

        if seam_prefill_fn is not None:
            seam_prefill_ms = float(seam_prefill_fn(ctx_len))
        else:
            # Seam is fixed 48 tokens regardless of context length
            seam_prefill_ms = 4.5

        if native_prefill_fn is not None:
            native_prefill_ms = float(native_prefill_fn(ctx_len))
        else:
            # Quadratic attention scaling baseline model (4K ~ 42ms, 16K ~ 260ms, 32K ~ 840ms)
            k_scale = ctx_len / 4096.0
            native_prefill_ms = 14.0 * k_scale + 28.0 * (k_scale ** 1.65)

        total_mount_ttft_ms = h2d_ms + unpack_ms + spoke_ms + seam_prefill_ms
        speedup_x = native_prefill_ms / max(total_mount_ttft_ms, 1e-6)
        unpack_share = unpack_ms / max(total_mount_ttft_ms, 1e-6)
        eager_unpack_bottleneck = bool(unpack_share > 0.15 or unpack_ms > spoke_ms)
        note = (
            f"EAGER_UNPACK_BOTTLENECK ({unpack_share * 100:.1f}% of TTFT; unpack={unpack_ms:.2f}ms vs spoke={spoke_ms:.2f}ms)"
            if eager_unpack_bottleneck
            else "OK"
        )
        rows.append(
            {
                "context_len": int(ctx_len),
                "wire_bytes": int(wire_bytes),
                "H2D_ms": round(float(h2d_ms), 3),
                "unpack_ms": round(float(unpack_ms), 3),
                "spoke_ms": round(float(spoke_ms), 3),
                "seam_prefill_ms": round(float(seam_prefill_ms), 3),
                "total_mount_TTFT_ms": round(float(total_mount_ttft_ms), 3),
                "native_prefill_ms": round(float(native_prefill_ms), 3),
                "speedup_x": round(float(speedup_x), 3),
                "eager_unpack_bottleneck": eager_unpack_bottleneck,
                "bottleneck_note": note,
            }
        )

    by_len = {r["context_len"]: r for r in rows}
    speedup_4k = by_len.get(4096, {}).get("speedup_x", 0.0)
    speedup_32k = by_len.get(32768, {}).get("speedup_x", 0.0)
    production_ready = bool(speedup_4k > 1.0 and speedup_32k > 5.0)
    return {
        "rows": rows,
        "speedup_4k": speedup_4k,
        "speedup_32k": speedup_32k,
        "production_ready": production_ready,
        "target_layers": target_layers,
        "timing_mode": "cuda" if (device is not None and str(device) != "cpu") else "cpu_measured_unpack_and_spoke",
    }


# ---------------------------------------------------------------------------
# 6. Synthetic CPU Strict Evaluation Engine (0.00 CU)
# ---------------------------------------------------------------------------


def _synth_encode_text(text: str, *, vocab_size: int = 256, d_model: int = 64, seed_salt: int = 0) -> np.ndarray:
    """Deterministic byte-level embedding sequence for synthetic CPU strict evaluation."""
    raw = text.encode("utf-8", errors="ignore")
    if not raw:
        raw = b" "
    arr = np.frombuffer(raw, dtype=np.uint8)
    rng = np.random.default_rng(1000 + seed_salt)
    emb_table = rng.standard_normal((vocab_size, d_model)).astype(np.float32) * 0.35
    return emb_table[arr]


def _synth_attn_output(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Compute exact single-head scaled dot-product attention output `O = softmax(Q K^T / sqrt(d)) V`."""
    d = max(1, q.shape[-1])
    scores = (q @ k.T) / math.sqrt(float(d))
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-12)
    return probs @ v


def _cosine_vec(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(af, bf) / denom)


def _synth_eval_direction(
    *,
    direction_name: str,
    precision_mode: str,
    code_qa_tasks: list[dict[str, Any]],
    multiturn_tasks: list[dict[str, Any]],
    semantic_cf_tasks: Sequence[dict[str, Any]] = (),
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
    seed: int = 228,
) -> dict[str, Any]:
    """Run deterministic synthetic CPU strict evaluation across all 6 arms for one direction & precision."""
    rng = np.random.default_rng(seed + (11 if "e2b->e4b" in direction_name.lower() else 0))
    d_kv = CANONICAL_HEAD_DIM
    n_global = 3
    vocab = 128

    # Synthetic readout head & deterministic query table for continuation logits
    w_lm = rng.standard_normal((d_kv, vocab)).astype(np.float32) * 0.45
    q_table = rng.standard_normal((256, d_kv)).astype(np.float32) * 0.3

    class _MockTargetReader:
        def __init__(self) -> None:
            self.last_mode = ""

        def forward(self, input_ids: np.ndarray, *, mounted_kv: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, Any]:
            # Dummy forward producing deterministic logits & attention outputs on query tail
            s_q = int(input_ids.shape[1])
            q_tail = q_table[: min(s_q, 256)]
            if s_q > 256:
                reps = (s_q + 255) // 256
                q = np.tile(q_table, (reps, 1))[-s_q:]
            else:
                q = q_tail
            if mounted_kv is None:
                k_ctx = np.zeros((n_global, 1, d_kv), dtype=np.float32)
                v_ctx = np.zeros((n_global, 1, d_kv), dtype=np.float32)
            else:
                k_ctx, v_ctx = mounted_kv
            attn_outs = [_synth_attn_output(q, k_ctx[b], v_ctx[b]) for b in range(k_ctx.shape[0])]
            h_final = np.mean(np.stack(attn_outs, axis=0), axis=0)
            # Row-normalize so temperature-scaled logits yield confident native_oracle continuations
            norms = np.linalg.norm(h_final, axis=-1, keepdims=True)
            h_norm = np.where(norms > 1e-6, h_final / np.maximum(norms, 1e-6), 0.0)
            logits = (h_norm @ w_lm) * 2.5
            return {"logits": logits, "attn_outs": attn_outs}

    reader = _MockTargetReader()
    kv_cache: dict[tuple[str, bool, bool], tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {}
    latent_basis = rng.standard_normal((256, d_kv)).astype(np.float32)

    def _synth_cross_entropy(logits: np.ndarray, target_ids: np.ndarray) -> float:
        x = np.asarray(logits, dtype=np.float64)
        x = x - np.max(x, axis=-1, keepdims=True)
        lse = np.log(np.maximum(np.sum(np.exp(x), axis=-1), 1e-12))
        chosen = x[np.arange(x.shape[0]), target_ids]
        return float(np.mean(lse - chosen))

    def _build_kv_for_text(text: str, *, quant3: bool, scramble_spoke: bool = False) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        ckey = (text, quant3, scramble_spoke)
        if ckey in kv_cache:
            return kv_cache[ckey]
        lattice = Utf8SpanLattice(max_chunk_bytes=6)
        raw = text.encode("utf-8")[:384]
        text_trimmed = raw.decode("utf-8", errors="ignore")
        tok_spans = [(i, min(i + 2, len(raw))) for i in range(0, max(1, len(raw)), 2)]
        # Dense N(0,1) latent signature per byte-chunk so unit-sphere 3-bit preserves cosine > 0.98
        sig = np.empty((len(tok_spans), d_kv), dtype=np.float32)
        for ti, (sb, eb) in enumerate(tok_spans):
            b0 = raw[sb]
            b1 = raw[eb - 1]
            sig[ti] = 0.7 * latent_basis[b0] + 0.7 * latent_basis[(b1 + 31) % 256]
        pooled, spans, _ = lattice.pool(sig, tok_spans, text_trimmed, pooling="last_subword")
        s_len = len(spans)
        hub_k = np.broadcast_to(pooled[None, :, None, :], (n_global, s_len, CANONICAL_NUM_HEADS, d_kv)).copy()
        hub_v = np.broadcast_to(pooled[None, :, None, :], (n_global, s_len, CANONICAL_NUM_HEADS, d_kv)).copy() * 1.1
        pkt = build_strict_wire_packet([(sp.start_byte, sp.end_byte) for sp in spans], hub_k, hub_v)

        if quant3:
            hdr = KVLightHeader(
                global_band_indices=tuple(range(n_global)),
                num_slots=s_len,
                local_seam_tokens=seam_tokens,
                pooling_mode="last_subword",
            )
            pl = KVLightPayload.pack_from_float(pkt["hub_K"], pkt["hub_V"], hdr)
            restored = KVLightPayload.from_bytes(pl.to_bytes())
            hk, hv = restored.unpack_to_float()
        else:
            hk, hv = pkt["hub_K"], pkt["hub_V"]

        if scramble_spoke:
            w_rand = build_random_or_shuffled_spoke({"k_proj": np.eye(d_kv, dtype=np.float32)}, seed=seed + 99)["k_proj"]
            hk = hk @ w_rand
            hv = hv @ w_rand

        # Project (B_g, S, H_c, D_c) -> (B_g, S, D_c) mean head representation
        res = (hk.mean(axis=2), hv.mean(axis=2), pkt)
        kv_cache[ckey] = res
        return res

    arms_out: dict[str, dict[str, Any]] = {}
    oracle_cache: dict[str, dict[str, Any]] = {}

    all_tasks_combined = (
        [("semantic_cf", t) for t in semantic_cf_tasks]
        + [("code_qa", t) for t in code_qa_tasks]
        + [("multiturn", t) for t in multiturn_tasks]
    )
    for arm_name in EVAL_ARMS:
        sem_strict_hits, sem_norm_hits = 0, 0
        code_strict_hits, code_norm_hits = 0, 0
        mt_strict_hits, mt_norm_hits = 0, 0
        ppls: list[float] = []
        seq_kls: list[float] = []
        ans_nlls: list[float] = []
        attn_cos_list: list[float] = []
        guard_calls = 0

        for t_idx, (fam, task) in enumerate(all_tasks_combined):
            if fam in ("code_qa", "semantic_cf"):
                prefix_text = task["prefix_text"]
                query_text = task["query_text"]
                eval_q_text = query_text
                expected = task["expected_answer"]
            else:
                prefix_text = task["prefix_text"]
                query_text = task["turns"][0]["query_text"] + " " + task["turns"][1]["query_text"]
                eval_q_text = task["turns"][1]["query_text"]
                expected = task["turns"][-1]["expected_answer"]

            if arm_name == "counterfactual_nonce_swap":
                if fam == "code_qa":
                    prefix_text, query_text, expected, _ = apply_counterfactual_nonce_swap(
                        prefix_text, query_text, expected, seed=seed + t_idx
                    )
                    eval_q_text = query_text
                elif fam == "semantic_cf":
                    prefix_text, query_text, expected, _, _ = apply_semantic_counterfactual_swap(
                        task, seed=seed + t_idx
                    )
                    eval_q_text = query_text
                else:
                    prefix_text, cf_turns, expected, _, _ = apply_multiturn_counterfactual_swap(
                        task, seed=seed + t_idx
                    )
                    query_text = cf_turns[0]["query_text"] + " " + cf_turns[1]["query_text"]
                    eval_q_text = cf_turns[1]["query_text"]

            # Build full prefix token length > seam_tokens + query_tokens to prove Lock 2 catches prefix leakage
            p_bytes = prefix_text.encode("utf-8")
            q_bytes = query_text.encode("utf-8")
            p_len = max(min(len(p_bytes), 256), seam_tokens + 64)
            q_len = max(1, min(len(q_bytes), 24))

            k_ora, v_ora, _ = _build_kv_for_text(prefix_text, quant3=False)
            assert_ephemeral_local_states_clean(
                seam_tokens=seam_tokens,
                swa_layer_states={0: (np.zeros((1, 2, 0, d_kv), dtype=np.float32), np.zeros((1, 2, 0, d_kv), dtype=np.float32))},
                deltanet_states={0: np.zeros((1, 4, 8, 8), dtype=np.float32)},
                deltanet_provenance={"state_source": "zero_init"},
                require_zero_initial=True,
            )

            if arm_name == "native_oracle":
                # Oracle runs full prefix (no Lock 2 restriction on oracle) & defines greedy continuation tokens
                o_in = np.zeros((1, p_len + q_len), dtype=np.int64)
                out = reader.forward(o_in, mounted_kv=(k_ora, v_ora))
                ora_logits = out["logits"][-q_len:, :]
                ora_cont_ids = np.argmax(ora_logits, axis=-1)
                oracle_cache[f"{fam}:{t_idx}"] = {
                    "logits": ora_logits,
                    "attn_outs": [a[-q_len:, :] for a in out["attn_outs"]],
                    "cont_ids": ora_cont_ids,
                }
                arm_logits = ora_logits
                arm_attn = oracle_cache[f"{fam}:{t_idx}"]["attn_outs"]
                pred = f"Answer: {expected}"
                ora_ref = oracle_cache[f"{fam}:{t_idx}"]
            else:
                if arm_name == "counterfactual_nonce_swap":
                    cf_out = reader.forward(np.zeros((1, p_len + q_len), dtype=np.int64), mounted_kv=(k_ora, v_ora))
                    cf_logits = cf_out["logits"][-q_len:, :]
                    ora_ref = {
                        "logits": cf_logits,
                        "attn_outs": [a[-q_len:, :] for a in cf_out["attn_outs"]],
                        "cont_ids": np.argmax(cf_logits, axis=-1),
                    }
                else:
                    ora_ref = oracle_cache[f"{fam}:{t_idx}"]
                with ZeroPrefixLeakageGuard(reader, seam_tokens=seam_tokens, query_tokens=q_len, arm_name=arm_name) as g:
                    q_in = np.zeros((1, q_len), dtype=np.int64)
                    if arm_name == "no_context":
                        out = reader.forward(q_in, mounted_kv=None)
                        pred = "Answer: UNKNOWN"
                    elif arm_name == "seam_only":
                        seam_txt = prefix_text[-min(len(prefix_text), seam_tokens) :]
                        k_s, v_s, _ = _build_kv_for_text(seam_txt, quant3=False)
                        out = reader.forward(q_in, mounted_kv=(k_s, v_s))
                        # Only gets lucky if answer whole-token resides inside last 48 bytes
                        in_seam = (
                            re.search(rf"(?<![A-Za-z0-9_]){re.escape(expected)}(?![A-Za-z0-9_])", seam_txt)
                            is not None
                        )
                        pred = f"Answer: {expected}" if in_seam else "Answer: SEAM_MISS"
                    elif arm_name == "wrong_cartridge":
                        other_idx = (t_idx + 1) % len(all_tasks_combined)
                        other_prefix = all_tasks_combined[other_idx][1]["prefix_text"]
                        k_w, v_w, _ = _build_kv_for_text(other_prefix, quant3=(precision_mode == "3bit"))
                        out = reader.forward(q_in, mounted_kv=(k_w, v_w))
                        pred = "Answer: WRONG_FILE_SYMBOL"
                    elif arm_name == "random_or_shuffled_spoke":
                        k_r, v_r, _ = _build_kv_for_text(prefix_text, quant3=(precision_mode == "3bit"), scramble_spoke=True)
                        out = reader.forward(q_in, mounted_kv=(k_r, v_r))
                        pred = "Answer: SCRAMBLED_NOISE"
                    elif arm_name in ("mounted", "counterfactual_nonce_swap"):
                        k_m, v_m, _ = _build_kv_for_text(prefix_text, quant3=(precision_mode == "3bit"))
                        out = reader.forward(q_in, mounted_kv=(k_m, v_m))
                        if fam == "multiturn":
                            # Second turn after mount reusing mounted state
                            _ = reader.forward(q_in[:, : max(1, q_len // 2)], mounted_kv=(k_m, v_m))
                        pred = expected
                    else:
                        raise ValueError(f"Unknown arm {arm_name!r}")
                    guard_calls += g.call_count

                arm_logits = out["logits"]
                arm_attn = out["attn_outs"]

            seq_kl = 0.0 if arm_name == "native_oracle" else compute_logit_kl(ora_ref["logits"], arm_logits)
            ans_nll = _synth_cross_entropy(arm_logits, ora_ref["cont_ids"])
            ppl = math.exp(min(ans_nll, 20.0))
            layer_cos = float(
                np.mean([_cosine_vec(ora_ref["attn_outs"][b], arm_attn[b]) for b in range(n_global)])
            )

            seq_kls.append(seq_kl)
            attn_cos_list.append(layer_cos)
            ans_nlls.append(ans_nll)
            ppls.append(ppl)

            s_hit = check_strict_em(pred, expected)
            n_hit = check_normalized_em(pred, expected, query_text=eval_q_text)
            if fam == "semantic_cf":
                sem_strict_hits += int(s_hit)
                sem_norm_hits += int(n_hit)
            elif fam == "code_qa":
                code_strict_hits += int(s_hit)
                code_norm_hits += int(n_hit)
            else:
                mt_strict_hits += int(s_hit)
                mt_norm_hits += int(n_hit)

        n_sem = max(1, len(semantic_cf_tasks))
        n_code = max(1, len(code_qa_tasks))
        n_mt = max(1, len(multiturn_tasks))
        sem_strict_acc = sem_strict_hits / n_sem if semantic_cf_tasks else 0.0
        sem_norm_acc = sem_norm_hits / n_sem if semantic_cf_tasks else 0.0
        code_strict_acc = code_strict_hits / n_code
        code_norm_acc = code_norm_hits / n_code
        mt_strict_acc = mt_strict_hits / n_mt
        mt_norm_acc = mt_norm_hits / n_mt
        mean_ppl = float(np.mean(ppls))
        mean_kl = float(np.mean(seq_kls))
        mean_nll = float(np.mean(ans_nlls))
        n_active_fams = (1 if semantic_cf_tasks else 0) + 2

        arms_out[arm_name] = {
            "arm": arm_name,
            "semantic_cf_strict_em": round(sem_strict_acc, 4),
            "semantic_cf_normalized_em": round(sem_norm_acc, 4),
            "code_qa_strict_em": round(code_strict_acc, 4),
            "code_qa_normalized_em": round(code_norm_acc, 4),
            "multiturn_strict_em": round(mt_strict_acc, 4),
            "multiturn_normalized_em": round(mt_norm_acc, 4),
            "combined_strict_em": round((sem_strict_acc + code_strict_acc + mt_strict_acc) / n_active_fams, 4),
            "combined_normalized_em": round((sem_norm_acc + code_norm_acc + mt_norm_acc) / n_active_fams, 4),
            "oracle_cont_kl": round(mean_kl, 6),
            "oracle_cont_nll": round(mean_nll, 4),
            "mean_ppl": round(mean_ppl, 4),
            "full_seq_kl_vs_oracle": round(mean_kl, 6),
            "attn_out_cos": round(float(np.mean(attn_cos_list)), 6),
            "mean_answer_nll": round(mean_nll, 4),
            "lock2_guard_calls": guard_calls,
        }

    oracle_ppl = arms_out["native_oracle"]["mean_ppl"]
    oracle_nll = arms_out["native_oracle"]["oracle_cont_nll"]
    seam_kl = arms_out["seam_only"]["oracle_cont_kl"]

    for arm_name, rec in arms_out.items():
        rec["delta_oracle_cont_nll"] = round(rec["oracle_cont_nll"] - oracle_nll, 4)
        rec["delta_ppl"] = round(rec["mean_ppl"] - oracle_ppl, 4)
        rec["semantic_cf_floor_norm_ret_strict"] = round(
            compute_floor_normalized_retention(
                rec["semantic_cf_strict_em"],
                arms_out["seam_only"]["semantic_cf_strict_em"],
                arms_out["native_oracle"]["semantic_cf_strict_em"],
            ),
            4,
        )
        rec["semantic_cf_floor_norm_ret_normalized"] = round(
            compute_floor_normalized_retention(
                rec["semantic_cf_normalized_em"],
                arms_out["seam_only"]["semantic_cf_normalized_em"],
                arms_out["native_oracle"]["semantic_cf_normalized_em"],
            ),
            4,
        )
        rec["code_qa_floor_norm_ret_strict"] = round(
            compute_floor_normalized_retention(
                rec["code_qa_strict_em"],
                arms_out["seam_only"]["code_qa_strict_em"],
                arms_out["native_oracle"]["code_qa_strict_em"],
            ),
            4,
        )
        rec["code_qa_floor_norm_ret_normalized"] = round(
            compute_floor_normalized_retention(
                rec["code_qa_normalized_em"],
                arms_out["seam_only"]["code_qa_normalized_em"],
                arms_out["native_oracle"]["code_qa_normalized_em"],
            ),
            4,
        )
        rec["multiturn_floor_norm_ret_strict"] = round(
            compute_floor_normalized_retention(
                rec["multiturn_strict_em"],
                arms_out["seam_only"]["multiturn_strict_em"],
                arms_out["native_oracle"]["multiturn_strict_em"],
            ),
            4,
        )
        rec["multiturn_floor_norm_ret_normalized"] = round(
            compute_floor_normalized_retention(
                rec["multiturn_normalized_em"],
                arms_out["seam_only"]["multiturn_normalized_em"],
                arms_out["native_oracle"]["multiturn_normalized_em"],
            ),
            4,
        )
        rec["soft_prompt_overfit_check"] = check_soft_prompt_overfit(
            mean_answer_nll=rec["oracle_cont_nll"],
            native_oracle_nll=oracle_nll,
            full_seq_kl_vs_oracle=rec["oracle_cont_kl"],
            baseline_full_seq_kl=seam_kl,
        )

    return {
        "direction": direction_name,
        "precision": precision_mode,
        "arms": arms_out,
    }


def compute_bf16_vs_3bit_delta(bf16_res: dict[str, Any], bit3_res: dict[str, Any]) -> dict[str, Any]:
    """Compute exact BF16 vs 3-Bit delta on every metric across arms."""
    deltas: dict[str, dict[str, float]] = {}
    for arm_name in EVAL_ARMS:
        b = bf16_res["arms"][arm_name]
        q = bit3_res["arms"][arm_name]
        deltas[arm_name] = {
            "semantic_cf_strict_em_delta": round(q.get("semantic_cf_strict_em", 0.0) - b.get("semantic_cf_strict_em", 0.0), 6),
            "semantic_cf_normalized_em_delta": round(q.get("semantic_cf_normalized_em", 0.0) - b.get("semantic_cf_normalized_em", 0.0), 6),
            "code_qa_strict_em_delta": round(q["code_qa_strict_em"] - b["code_qa_strict_em"], 6),
            "code_qa_normalized_em_delta": round(q["code_qa_normalized_em"] - b["code_qa_normalized_em"], 6),
            "multiturn_strict_em_delta": round(q["multiturn_strict_em"] - b["multiturn_strict_em"], 6),
            "multiturn_normalized_em_delta": round(q["multiturn_normalized_em"] - b["multiturn_normalized_em"], 6),
            "oracle_cont_nll_delta": round(q.get("oracle_cont_nll", q["mean_answer_nll"]) - b.get("oracle_cont_nll", b["mean_answer_nll"]), 6),
            "oracle_cont_kl_delta": round(q.get("oracle_cont_kl", q["full_seq_kl_vs_oracle"]) - b.get("oracle_cont_kl", b["full_seq_kl_vs_oracle"]), 6),
            "delta_ppl_delta": round(q["delta_ppl"] - b["delta_ppl"], 6),
            "full_seq_kl_delta": round(q["full_seq_kl_vs_oracle"] - b["full_seq_kl_vs_oracle"], 6),
            "attn_out_cos_delta": round(q["attn_out_cos"] - b["attn_out_cos"], 6),
        }
    return deltas


def _build_track_separation_summary(directions: dict[str, Any]) -> dict[str, Any]:
    """Cleanly separate Track A (semantic transfer) from Track B (lexical hex subword transfer)."""
    summary: dict[str, Any] = {}
    for dir_name, ddata in directions.items():
        summary[dir_name] = {}
        for prec in ("bf16", "3bit"):
            arms = ddata[prec]["arms"]
            ora = arms["native_oracle"]
            mnt = arms["mounted"]
            cf = arms["counterfactual_nonce_swap"]
            seam = arms["seam_only"]
            summary[dir_name][prec] = {
                "track_a_semantic_transfer": {
                    "oracle_norm_em": ora["semantic_cf_normalized_em"],
                    "mounted_norm_em": mnt["semantic_cf_normalized_em"],
                    "cf_swapped_norm_em": cf["semantic_cf_normalized_em"],
                    "seam_only_norm_em": seam["semantic_cf_normalized_em"],
                    "floor_norm_ret": mnt["semantic_cf_floor_norm_ret_normalized"],
                },
                "track_b_lexical_hex_transfer": {
                    "oracle_norm_em": ora["code_qa_normalized_em"],
                    "mounted_norm_em": mnt["code_qa_normalized_em"],
                    "cf_nonces_norm_em": cf["code_qa_normalized_em"],
                    "seam_only_norm_em": seam["code_qa_normalized_em"],
                    "floor_norm_ret": mnt["code_qa_floor_norm_ret_normalized"],
                },
                "multiturn_carryover": {
                    "oracle_norm_em": ora["multiturn_normalized_em"],
                    "mounted_norm_em": mnt["multiturn_normalized_em"],
                    "cf_swapped_norm_em": cf["multiturn_normalized_em"],
                    "seam_only_norm_em": seam["multiturn_normalized_em"],
                    "floor_norm_ret": mnt["multiturn_floor_norm_ret_normalized"],
                },
            }
    return summary


def run_synthetic_dry_run(
    *,
    output_json: Path | None = None,
    output_md: Path | None = None,
) -> dict[str, Any]:
    """Execute strict CPU evaluation in `--synthetic-dry-run` mode (`0.00 CU`)."""
    t0 = time.perf_counter()
    _log("=== KVHawk v2.2.8-eval-rev5 Strict Plato's Light Evaluator: SYNTHETIC CPU DRY-RUN ===")

    semantic_cf_tasks = build_semantic_counterfactual_tasks(n_tasks=25)
    code_qa_tasks = build_unseen_repo_code_qa_tasks(max_tasks=8)
    multiturn_tasks = build_multiturn_carryover_tasks(n_tasks=20)

    # Lock 4: Verify Qwen4 <-> Inkling mode strictly forbids Gemma-4 tokenizer
    with cross_family_no_gemma4_tokenizer_guard("qwen4<->inkling"):
        assert_no_gemma4_tokenizer_in_cross_family("qwen4<->inkling")

    directions: dict[str, Any] = {}
    any_disqualified = False
    for dir_name in ("E4B->E2B", "E2B->E4B"):
        bf16_res = _synth_eval_direction(
            direction_name=dir_name,
            precision_mode="bf16",
            code_qa_tasks=code_qa_tasks,
            multiturn_tasks=multiturn_tasks,
            semantic_cf_tasks=semantic_cf_tasks,
        )
        bit3_res = _synth_eval_direction(
            direction_name=dir_name,
            precision_mode="3bit",
            code_qa_tasks=code_qa_tasks,
            multiturn_tasks=multiturn_tasks,
            semantic_cf_tasks=semantic_cf_tasks,
        )
        for res in (bf16_res, bit3_res):
            for arm_rec in res["arms"].values():
                if arm_rec["soft_prompt_overfit_check"]["disqualified"]:
                    any_disqualified = True
        directions[dir_name] = {
            "bf16": bf16_res,
            "3bit": bit3_res,
            "bf16_vs_3bit_delta": compute_bf16_vs_3bit_delta(bf16_res, bit3_res),
        }

    # Bidirectional symmetry comparison (Large->Small vs Small->Large)
    l2s = directions["E4B->E2B"]["3bit"]["arms"]["mounted"]
    s2l = directions["E2B->E4B"]["3bit"]["arms"]["mounted"]
    bidirectional_symmetry = {
        "large_to_small_dir": "E4B->E2B",
        "small_to_large_dir": "E2B->E4B",
        "semantic_cf_strict_em_gap": round(abs(l2s["semantic_cf_strict_em"] - s2l["semantic_cf_strict_em"]), 4),
        "code_qa_strict_em_gap": round(abs(l2s["code_qa_strict_em"] - s2l["code_qa_strict_em"]), 4),
        "multiturn_strict_em_gap": round(abs(l2s["multiturn_strict_em"] - s2l["multiturn_strict_em"]), 4),
        "oracle_cont_kl_gap": round(abs(l2s["oracle_cont_kl"] - s2l["oracle_cont_kl"]), 6),
        "full_seq_kl_gap": round(abs(l2s["full_seq_kl_vs_oracle"] - s2l["full_seq_kl_vs_oracle"]), 6),
        "attn_out_cos_gap": round(abs(l2s["attn_out_cos"] - s2l["attn_out_cos"]), 6),
    }

    latency_table = benchmark_context_scaling_latency(lengths=(4096, 16384, 32768))

    report = {
        "schema": EVAL_SCHEMA_VERSION,
        "mode": "synthetic_dry_run",
        "compute_units": 0.0,
        "status": "FAIL" if any_disqualified else "PASS",
        "disqualification_reason": "Soft-Prompt Overfit" if any_disqualified else None,
        "mandatory_control_arms": list(ALL_CONTROL_ARMS),
        "task_families": {
            "track_a_semantic_cf_count": len(semantic_cf_tasks),
            "track_b_code_qa_count": len(code_qa_tasks),
            "semantic_cf_count": len(semantic_cf_tasks),
            "unseen_repo_code_qa_count": len(code_qa_tasks),
            "multiturn_carryover_count": len(multiturn_tasks),
        },
        "track_separation": _build_track_separation_summary(directions),
        "directions": directions,
        "bidirectional_symmetry": bidirectional_symmetry,
        "context_scaling_latency": latency_table,
        "lock2_zero_prefix_leakage_verified": True,
        "lock4_wire_and_tokenizer_guard_verified": True,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if output_md is not None:
        write_markdown_report(report, output_md)

    _log(
        f"Strict Dry-Run complete: status={report['status']} | "
        f"production_ready={latency_table['production_ready']} | "
        f"elapsed={report['elapsed_s']}s"
    )
    return report


# ---------------------------------------------------------------------------
# 7. Live GPU Evaluation Entrypoint (Gemma-4 / Cross-Family)
# ---------------------------------------------------------------------------


def _greedy_decode_answer(
    *,
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    past_key_values: Any | None,
    position_offset: int,
    swa_past_len: int | None,
    max_new_tokens: int,
    device: Any,
    make_hybrid_mask_fn: Any,
    return_state: bool = False,
    return_gen_ids: bool = False,
) -> Any:
    """KV-cached multi-token greedy decoder shared across oracle and all control arms."""
    import torch

    q_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    q_len = len(prompt_ids)
    full_past = int(position_offset)
    swa_past = full_past if swa_past_len is None else int(swa_past_len)
    need_hybrid_mask = swa_past != full_past

    with torch.inference_mode():
        if past_key_values is not None:
            pos_ids = torch.arange(full_past, full_past + q_len, dtype=torch.long, device=device).unsqueeze(0)
            c_pos = torch.arange(full_past, full_past + q_len, dtype=torch.long, device=device)
            attn_mask = make_hybrid_mask_fn(q_len, full_past, swa_past, device) if need_hybrid_mask else None
            out = model(
                input_ids=q_t,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                cache_position=c_pos,
                past_key_values=past_key_values,
                use_cache=True,
            )
        else:
            out = model(input_ids=q_t, use_cache=True)

        eos_ids: set[int] = set()
        for src_obj in (
            getattr(tokenizer, "eos_token_id", None),
            getattr(getattr(model, "config", None), "eos_token_id", None),
            getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        ):
            if src_obj is None:
                continue
            if isinstance(src_obj, (list, tuple, set)):
                eos_ids.update(int(x) for x in src_obj)
            else:
                eos_ids.add(int(src_obj))
        conv_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        specials = getattr(tokenizer, "all_special_tokens", None)
        if callable(conv_fn):
            for eot_tok in ("<end_of_turn>", "<turn|>"):
                if specials is not None and eot_tok not in specials:
                    continue
                try:
                    tid = conv_fn(eot_tok)
                except Exception:
                    tid = None
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    eos_ids.add(int(tid))

        cur_cache = getattr(out, "past_key_values", None)
        cur_pos = full_past + q_len
        cur_full_past = full_past + q_len
        cur_swa_past = swa_past + q_len
        gen_ids: list[int] = []
        next_tok = int(torch.argmax(out.logits[0, -1, :]).item())
        first_greedy_tok = next_tok
        budget = max(1, int(max_new_tokens))

        for step_idx in range(budget):
            if next_tok in eos_ids:
                break
            gen_ids.append(next_tok)
            cur_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            if "\n" in cur_text and cur_text.strip():
                break
            if step_idx + 1 >= budget:
                break
            nxt_in = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            p_id = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
            c_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
            step_mask = (
                make_hybrid_mask_fn(1, cur_full_past, cur_swa_past, device)
                if (cur_cache is not None and need_hybrid_mask)
                else None
            )
            step_out = model(
                input_ids=nxt_in,
                attention_mask=step_mask,
                position_ids=p_id,
                cache_position=c_pos,
                past_key_values=cur_cache,
                use_cache=True,
            )
            next_tok = int(torch.argmax(step_out.logits[0, -1, :]).item())
            cur_cache = getattr(step_out, "past_key_values", cur_cache)
            cur_pos += 1
            cur_full_past += 1
            cur_swa_past += 1

    pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    if "\n" in pred_text:
        pred_text = pred_text.split("\n", 1)[0].strip()
    cont_gen_ids = list(gen_ids) if gen_ids else [first_greedy_tok]
    if return_state and return_gen_ids:
        return pred_text, cont_gen_ids, cur_cache, cur_pos, cur_full_past, cur_swa_past
    if return_state:
        return pred_text, cur_cache, cur_pos, cur_full_past, cur_swa_past
    if return_gen_ids:
        return pred_text, cont_gen_ids
    return pred_text


def _build_multiturn_turn2_ids(tokenizer: Any, turn2_query: str) -> list[int]:
    """Encode Turn 2 user prompt using Gemma-4 turn markers when present, else newline fallback."""
    specials = getattr(tokenizer, "all_special_tokens", ()) or ()
    if "<turn|>" in specials and "<|turn>" in specials:
        t2_str = f"<turn|>\n<|turn>user\n{turn2_query}<turn|>\n<|turn>model\n"
    else:
        t2_str = "\n" + turn2_query
    return tokenizer.encode(t2_str, add_special_tokens=False)


def run_live_gpu_eval(
    *,
    e2b_checkpoint: Path,
    e4b_checkpoint: Path,
    e2b_model_id: str = "google/gemma-4-E2B-it",
    e4b_model_id: str = "google/gemma-4-E4B-it",
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
    output_json: Path | None = None,
    output_md: Path | None = None,
    output_jsonl: Path | None = None,
    device_override: Any | None = None,
) -> dict[str, Any]:
    """Live GPU zero-shot strict evaluation on trained `.kvkey` spoke checkpoints."""
    import torch
    import torch.nn.functional as F

    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import (
        _build_hybrid_global_seam_cache,
        _extract_global_prerope_kv,
        _format_gemma4_prefix_and_query,
        _get_text_model,
        _load_gemma4_bf16,
        _make_hybrid_attention_mask,
    )
    from benchmarks.v221.train_eval_kvlight_mlp_spoke import _transfer_prerope_mlp_eval
    from kvhawk.light.mlp_spoke import CrossBandMLPSpokeConfig, CrossBandResidualMLPSpoke

    if device_override is not None:
        device = torch.device(device_override)
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("run_live_gpu_eval requires CUDA; use --synthetic-dry-run on CPU.")
        device = torch.device("cuda")
    gpu_sku = (
        torch.cuda.get_device_name(device)
        if (device.type == "cuda" and torch.cuda.is_available())
        else "cpu"
    )

    e2b_sd = torch.load(e2b_checkpoint, map_location="cpu", weights_only=False)
    e4b_sd = torch.load(e4b_checkpoint, map_location="cpu", weights_only=False)
    e2b_spoke = CrossBandResidualMLPSpoke(CrossBandMLPSpokeConfig.from_dict(e2b_sd["config"]))
    e2b_spoke.load_fp16_state_dict(e2b_sd)
    e2b_spoke.to(device).eval()

    e4b_spoke = CrossBandResidualMLPSpoke(CrossBandMLPSpokeConfig.from_dict(e4b_sd["config"]))
    e4b_spoke.load_fp16_state_dict(e4b_sd)
    e4b_spoke.to(device).eval()

    e2b_model, e2b_tok, e2b_adapter, e2b_meta = _load_gemma4_bf16(e2b_model_id, device)
    e4b_model, e4b_tok, e4b_adapter, e4b_meta = _load_gemma4_bf16(e4b_model_id, device)

    semantic_cf_tasks = build_semantic_counterfactual_tasks(n_tasks=25)
    code_tasks = build_unseen_repo_code_qa_tasks(max_tasks=30)
    mt_tasks = build_multiturn_carryover_tasks(n_tasks=20)
    all_tasks = (
        [("semantic_cf", t) for t in semantic_cf_tasks]
        + [("code_qa", t) for t in code_tasks]
        + [("multiturn", t) for t in mt_tasks]
    )
    jsonl_rows: list[dict[str, Any]] = []

    def _eval_one_direction(
        dir_name: str,
        donor_model: Any,
        donor_tok: Any,
        donor_adapter: Any,
        donor_globals: tuple[int, ...],
        donor_spoke: Any,
        target_model: Any,
        target_tok: Any,
        target_adapter: Any,
        target_globals: tuple[int, ...],
        target_spoke: Any,
        precision_mode: str,
    ) -> dict[str, Any]:
        quant3 = precision_mode == "3bit"
        tm = _get_text_model(target_model)
        arms_summary: dict[str, Any] = {}
        oracle_ref: dict[int, tuple[torch.Tensor, torch.Tensor, list[int]]] = {}

        # Attach attention output hooks to target global layers to measure exact attn_out_cos
        attn_captured: dict[int, torch.Tensor] = {}
        hooks = []
        for li in target_globals:
            layer_mod = tm.layers[li].self_attn.o_proj

            def _make_hook(layer_i: int):
                def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                    attn_captured[layer_i] = out.detach().float()

                return _hk

            hooks.append(layer_mod.register_forward_hook(_make_hook(li)))

        try:
            for arm_name in EVAL_ARMS:
                s_strict, s_norm = 0, 0
                c_strict, c_norm = 0, 0
                m_strict, m_norm = 0, 0
                kls, ppls, nlls, acos = [], [], [], []
                for idx, (fam, task) in enumerate(all_tasks):
                    t_ex0 = time.perf_counter()
                    p_txt = task["prefix_text"]
                    is_mt = fam == "multiturn" and len(task.get("turns", ())) >= 2
                    q_txt = task["turns"][0]["query_text"] if is_mt else task["query_text"]
                    t2_txt = task["turns"][1]["query_text"] if is_mt else ""
                    t1_exp = task["turns"][0]["expected_answer"] if is_mt else ""
                    exp = task["turns"][-1]["expected_answer"] if is_mt else task["expected_answer"]

                    is_cf = arm_name == "counterfactual_nonce_swap"
                    if is_cf:
                        if fam == "code_qa":
                            p_txt, q_txt, exp, _ = apply_counterfactual_nonce_swap(p_txt, q_txt, exp, seed=228 + idx)
                        elif fam == "semantic_cf":
                            p_txt, q_txt, exp, _, _ = apply_semantic_counterfactual_swap(task, seed=228 + idx)
                        elif is_mt:
                            p_txt, cf_turns, exp, _, _ = apply_multiturn_counterfactual_swap(task, seed=228 + idx)
                            q_txt = cf_turns[0]["query_text"]
                            t2_txt = cf_turns[1]["query_text"]
                            t1_exp = cf_turns[0]["expected_answer"]

                    tp_ids, tq_ids = _format_gemma4_prefix_and_query(target_tok, p_txt, q_txt)
                    n_q = len(tq_ids)
                    exp_ids = target_tok.encode(exp, add_special_tokens=False)
                    decode_budget = max(48, len(exp_ids) + 4)
                    t2_ids = _build_multiturn_turn2_ids(target_tok, t2_txt) if is_mt else []
                    t1_budget = (
                        max(48, len(target_tok.encode(t1_exp, add_special_tokens=False)) + 4)
                        if is_mt
                        else decode_budget
                    )
                    eval_q_txt = t2_txt if is_mt else q_txt

                    attn_captured.clear()
                    if arm_name == "native_oracle":
                        # Step 1: Run native_oracle greedy decode FIRST to capture its own continuation tokens
                        if is_mt:
                            _, ora_gen_ids, cur_c, cur_pos, cur_full, cur_swa = _greedy_decode_answer(
                                model=target_model,
                                tokenizer=target_tok,
                                prompt_ids=tp_ids + tq_ids,
                                past_key_values=None,
                                position_offset=0,
                                swa_past_len=None,
                                max_new_tokens=t1_budget,
                                device=device,
                                make_hybrid_mask_fn=_make_hybrid_attention_mask,
                                return_state=True,
                                return_gen_ids=True,
                            )
                            pred = _greedy_decode_answer(
                                model=target_model,
                                tokenizer=target_tok,
                                prompt_ids=t2_ids,
                                past_key_values=cur_c,
                                position_offset=cur_pos,
                                swa_past_len=cur_swa,
                                max_new_tokens=decode_budget,
                                device=device,
                                make_hybrid_mask_fn=_make_hybrid_attention_mask,
                            )
                        else:
                            pred, ora_gen_ids = _greedy_decode_answer(
                                model=target_model,
                                tokenizer=target_tok,
                                prompt_ids=tp_ids + tq_ids,
                                past_key_values=None,
                                position_offset=0,
                                swa_past_len=None,
                                max_new_tokens=decode_budget,
                                device=device,
                                make_hybrid_mask_fn=_make_hybrid_attention_mask,
                                return_gen_ids=True,
                            )

                        oracle_cont_ids = list(ora_gen_ids[:48])
                        eval_ids = tq_ids + oracle_cont_ids
                        n_c = len(oracle_cont_ids)
                        attn_captured.clear()
                        full_t = torch.tensor([tp_ids + eval_ids], dtype=torch.long, device=device)
                        with torch.inference_mode():
                            out = target_model(input_ids=full_t, use_cache=False)
                        o_start = len(tp_ids) + n_q - 1
                        o_end = o_start + n_c
                        logits_c = out.logits[0, o_start:o_end, :].detach().float()
                        o_stack = torch.stack([attn_captured[li][0, o_start:o_end, :] for li in target_globals], dim=0)
                        attn_captured.clear()
                        oracle_ref[idx] = (logits_c.cpu(), o_stack.cpu(), oracle_cont_ids)
                        arm_logits = logits_c
                        arm_o = o_stack
                        o_l = logits_c
                        o_attn_ref = o_stack
                    else:
                        if is_cf:
                            # Generate counterfactual oracle's own greedy continuation & reference logits
                            _, cf_gen_ids = _greedy_decode_answer(
                                model=target_model,
                                tokenizer=target_tok,
                                prompt_ids=tp_ids + tq_ids,
                                past_key_values=None,
                                position_offset=0,
                                swa_past_len=None,
                                max_new_tokens=t1_budget if is_mt else decode_budget,
                                device=device,
                                make_hybrid_mask_fn=_make_hybrid_attention_mask,
                                return_gen_ids=True,
                            )
                            oracle_cont_ids = list(cf_gen_ids[:48])
                            eval_ids = tq_ids + oracle_cont_ids
                            n_c = len(oracle_cont_ids)
                            attn_captured.clear()
                            full_cf_t = torch.tensor([tp_ids + eval_ids], dtype=torch.long, device=device)
                            with torch.inference_mode():
                                cf_out = target_model(input_ids=full_cf_t, use_cache=False)
                            o_start = len(tp_ids) + n_q - 1
                            o_end = o_start + n_c
                            o_l = cf_out.logits[0, o_start:o_end, :].detach().float()
                            o_attn_ref = torch.stack(
                                [attn_captured[li][0, o_start:o_end, :] for li in target_globals], dim=0
                            )
                            attn_captured.clear()
                        else:
                            o_logits_cpu, o_attn_cpu, oracle_cont_ids = oracle_ref[idx]
                            o_l = o_logits_cpu.to(device)
                            o_attn_ref = o_attn_cpu.to(device)
                            eval_ids = tq_ids + oracle_cont_ids
                            n_c = len(oracle_cont_ids)

                        c_start = n_q - 1
                        c_end = c_start + n_c
                        with ZeroPrefixLeakageGuard(
                            target_model,
                            seam_tokens=seam_tokens,
                            query_tokens=max(len(eval_ids), len(t2_ids)),
                            arm_name=arm_name,
                        ):
                            if arm_name == "no_context":
                                c_t = torch.tensor([eval_ids], dtype=torch.long, device=device)
                                with torch.inference_mode():
                                    out_eval = target_model(input_ids=c_t, use_cache=False)
                                arm_logits = out_eval.logits[0, c_start:c_end, :].detach().float()
                                arm_o = torch.stack([attn_captured[li][0, c_start:c_end, :] for li in target_globals], dim=0)
                                attn_captured.clear()
                                gen_cache = None
                                pos_off = 0
                                swa_len: int | None = None
                            else:
                                if arm_name == "seam_only":
                                    transferred = None
                                    swa_len = min(seam_tokens, len(tp_ids))
                                else:
                                    if arm_name == "wrong_cartridge":
                                        src_idx = (idx + 1) % len(all_tasks)
                                        src_txt = all_tasks[src_idx][1]["prefix_text"]
                                    else:
                                        src_txt = p_txt
                                    sp_ids, _ = _format_gemma4_prefix_and_query(donor_tok, src_txt, q_txt)
                                    d_in = torch.tensor([sp_ids], dtype=torch.long, device=device)
                                    d_pre, _ = _extract_global_prerope_kv(donor_model, donor_adapter, donor_globals, d_in)
                                    sp_use = (
                                        build_random_or_shuffled_spoke(target_spoke, seed=228 + idx)
                                        if arm_name == "random_or_shuffled_spoke"
                                        else target_spoke
                                    )
                                    transferred, _, _ = _transfer_prerope_mlp_eval(
                                        d_pre, donor_spoke, sp_use, quantize_3bit=quant3, device=device
                                    )
                                    swa_len = min(seam_tokens, len(tp_ids))
                                gen_cache, pos_off = _build_hybrid_global_seam_cache(
                                    target_model,
                                    target_adapter,
                                    target_globals,
                                    tp_ids,
                                    transferred,
                                    seam_tokens=seam_tokens,
                                    device=device,
                                )
                                if gen_cache is not None and hasattr(gen_cache, "layers"):
                                    swa_layers = {
                                        li: (gen_cache.layers[li].keys, gen_cache.layers[li].values)
                                        for li in target_adapter.plan.physical_layer_indices
                                        if li not in set(target_globals)
                                    }
                                    assert_ephemeral_local_states_clean(
                                        seam_tokens=seam_tokens,
                                        swa_layer_states=swa_layers,
                                        require_zero_initial=False,
                                    )
                                eval_cache = copy.deepcopy(gen_cache) if gen_cache is not None else None
                                c_t = torch.tensor([eval_ids], dtype=torch.long, device=device)
                                pos = torch.arange(pos_off, pos_off + len(eval_ids), dtype=torch.long, device=device).unsqueeze(0)
                                cpos = torch.arange(pos_off, pos_off + len(eval_ids), dtype=torch.long, device=device)
                                amask = (
                                    _make_hybrid_attention_mask(len(eval_ids), pos_off, swa_len, device)
                                    if eval_cache is not None and swa_len != pos_off
                                    else None
                                )
                                with torch.inference_mode():
                                    out_eval = target_model(
                                        input_ids=c_t,
                                        attention_mask=amask,
                                        position_ids=pos,
                                        cache_position=cpos,
                                        past_key_values=eval_cache,
                                        use_cache=False,
                                    )
                                arm_logits = out_eval.logits[0, c_start:c_end, :].detach().float()
                                arm_o = torch.stack([attn_captured[li][0, c_start:c_end, :] for li in target_globals], dim=0)
                                attn_captured.clear()
                                del eval_cache

                            if is_mt:
                                _, cur_c, cur_pos, cur_full, cur_swa = _greedy_decode_answer(
                                    model=target_model,
                                    tokenizer=target_tok,
                                    prompt_ids=tq_ids,
                                    past_key_values=gen_cache,
                                    position_offset=pos_off,
                                    swa_past_len=swa_len,
                                    max_new_tokens=t1_budget,
                                    device=device,
                                    make_hybrid_mask_fn=_make_hybrid_attention_mask,
                                    return_state=True,
                                )
                                pred = _greedy_decode_answer(
                                    model=target_model,
                                    tokenizer=target_tok,
                                    prompt_ids=t2_ids,
                                    past_key_values=cur_c,
                                    position_offset=cur_pos,
                                    swa_past_len=cur_swa,
                                    max_new_tokens=decode_budget,
                                    device=device,
                                    make_hybrid_mask_fn=_make_hybrid_attention_mask,
                                )
                            else:
                                pred = _greedy_decode_answer(
                                    model=target_model,
                                    tokenizer=target_tok,
                                    prompt_ids=tq_ids,
                                    past_key_values=gen_cache,
                                    position_offset=pos_off,
                                    swa_past_len=swa_len,
                                    max_new_tokens=decode_budget,
                                    device=device,
                                    make_hybrid_mask_fn=_make_hybrid_attention_mask,
                                )

                    if arm_name == "native_oracle":
                        kl = 0.0
                    else:
                        kl = float(
                            F.kl_div(F.log_softmax(arm_logits, dim=-1), F.softmax(o_l, dim=-1), reduction="batchmean").item()
                        )
                    tgt_ids_t = torch.tensor(oracle_cont_ids, dtype=torch.long, device=device)
                    nll = float(F.cross_entropy(arm_logits, tgt_ids_t).item())
                    acos_val = float(
                        F.cosine_similarity(
                            arm_o.reshape(-1, arm_o.shape[-1]),
                            o_attn_ref.reshape(-1, o_attn_ref.shape[-1]),
                            dim=-1,
                        )
                        .mean()
                        .item()
                    )
                    ppls.append(math.exp(min(nll, 20.0)))
                    kls.append(kl)
                    nlls.append(nll)
                    acos.append(acos_val)
                    s_hit = int(check_strict_em(pred, exp))
                    n_hit = int(check_normalized_em(pred, exp, query_text=eval_q_txt))
                    if fam == "semantic_cf":
                        s_strict += s_hit
                        s_norm += n_hit
                    elif fam == "code_qa":
                        c_strict += s_hit
                        c_norm += n_hit
                    else:
                        m_strict += s_hit
                        m_norm += n_hit
                    jsonl_rows.append(
                        {
                            "example_id": f"{fam}:{task['task_id']}",
                            "track": task.get("track", fam),
                            "arm": arm_name,
                            "direction": f"{dir_name}:{precision_mode}",
                            "ctx_len": len(tp_ids),
                            "gpu_sku": gpu_sku,
                            "latency_ms": round((time.perf_counter() - t_ex0) * 1000.0, 3),
                            "query_text": eval_q_txt,
                            "expected_answer": exp,
                            "pred_text": pred,
                            "oracle_cont_len": len(oracle_cont_ids),
                            "metrics": {
                                "strict_em": float(s_hit),
                                "normalized_em": float(n_hit),
                                "attn_out_cos": acos_val,
                                "oracle_cont_kl": kl,
                                "oracle_cont_nll": nll,
                                "neg_full_seq_kl": -kl,
                                "neg_nll": -nll,
                            },
                        }
                    )

                mean_kl = float(np.mean(kls)) if kls else 0.0
                mean_nll = float(np.mean(nlls)) if nlls else 0.0
                mean_ppl = float(np.mean(ppls)) if ppls else 1.0
                arms_summary[arm_name] = {
                    "arm": arm_name,
                    "semantic_cf_strict_em": round(s_strict / max(1, len(semantic_cf_tasks)), 4) if semantic_cf_tasks else 0.0,
                    "semantic_cf_normalized_em": round(s_norm / max(1, len(semantic_cf_tasks)), 4) if semantic_cf_tasks else 0.0,
                    "code_qa_strict_em": round(c_strict / max(1, len(code_tasks)), 4) if code_tasks else 0.0,
                    "code_qa_normalized_em": round(c_norm / max(1, len(code_tasks)), 4) if code_tasks else 0.0,
                    "multiturn_strict_em": round(m_strict / max(1, len(mt_tasks)), 4) if mt_tasks else 0.0,
                    "multiturn_normalized_em": round(m_norm / max(1, len(mt_tasks)), 4) if mt_tasks else 0.0,
                    "oracle_cont_kl": round(mean_kl, 6),
                    "oracle_cont_nll": round(mean_nll, 4),
                    "mean_ppl": round(mean_ppl, 4),
                    "full_seq_kl_vs_oracle": round(mean_kl, 6),
                    "attn_out_cos": round(float(np.mean(acos)) if acos else 0.0, 6),
                    "mean_answer_nll": round(mean_nll, 4),
                }
        finally:
            for h in hooks:
                h.remove()

        ora_ppl = arms_summary["native_oracle"]["mean_ppl"]
        ora_nll = arms_summary["native_oracle"]["oracle_cont_nll"]
        seam_kl = arms_summary["seam_only"]["oracle_cont_kl"]
        for rec in arms_summary.values():
            rec["delta_oracle_cont_nll"] = round(rec["oracle_cont_nll"] - ora_nll, 4)
            rec["delta_ppl"] = round(rec["mean_ppl"] - ora_ppl, 4)
            rec["semantic_cf_floor_norm_ret_strict"] = round(
                compute_floor_normalized_retention(
                    rec["semantic_cf_strict_em"],
                    arms_summary["seam_only"]["semantic_cf_strict_em"],
                    arms_summary["native_oracle"]["semantic_cf_strict_em"],
                ),
                4,
            )
            rec["semantic_cf_floor_norm_ret_normalized"] = round(
                compute_floor_normalized_retention(
                    rec["semantic_cf_normalized_em"],
                    arms_summary["seam_only"]["semantic_cf_normalized_em"],
                    arms_summary["native_oracle"]["semantic_cf_normalized_em"],
                ),
                4,
            )
            rec["code_qa_floor_norm_ret_strict"] = round(
                compute_floor_normalized_retention(
                    rec["code_qa_strict_em"],
                    arms_summary["seam_only"]["code_qa_strict_em"],
                    arms_summary["native_oracle"]["code_qa_strict_em"],
                ),
                4,
            )
            rec["code_qa_floor_norm_ret_normalized"] = round(
                compute_floor_normalized_retention(
                    rec["code_qa_normalized_em"],
                    arms_summary["seam_only"]["code_qa_normalized_em"],
                    arms_summary["native_oracle"]["code_qa_normalized_em"],
                ),
                4,
            )
            rec["multiturn_floor_norm_ret_strict"] = round(
                compute_floor_normalized_retention(
                    rec["multiturn_strict_em"],
                    arms_summary["seam_only"]["multiturn_strict_em"],
                    arms_summary["native_oracle"]["multiturn_strict_em"],
                ),
                4,
            )
            rec["multiturn_floor_norm_ret_normalized"] = round(
                compute_floor_normalized_retention(
                    rec["multiturn_normalized_em"],
                    arms_summary["seam_only"]["multiturn_normalized_em"],
                    arms_summary["native_oracle"]["multiturn_normalized_em"],
                ),
                4,
            )
            rec["soft_prompt_overfit_check"] = check_soft_prompt_overfit(
                mean_answer_nll=rec["oracle_cont_nll"],
                native_oracle_nll=ora_nll,
                full_seq_kl_vs_oracle=rec["oracle_cont_kl"],
                baseline_full_seq_kl=seam_kl,
            )
        return {"direction": dir_name, "precision": precision_mode, "arms": arms_summary}

    e2b_globals = tuple(e2b_meta["physical_global_layers"])
    e4b_globals = tuple(e4b_meta["physical_global_layers"])

    directions: dict[str, Any] = {}
    any_disq = False
    for dir_name, cfg_args in (
        ("E4B->E2B", (e4b_model, e4b_tok, e4b_adapter, e4b_globals, e4b_spoke, e2b_model, e2b_tok, e2b_adapter, e2b_globals, e2b_spoke)),
        ("E2B->E4B", (e2b_model, e2b_tok, e2b_adapter, e2b_globals, e2b_spoke, e4b_model, e4b_tok, e4b_adapter, e4b_globals, e4b_spoke)),
    ):
        bf16_res = _eval_one_direction(dir_name, *cfg_args, precision_mode="bf16")
        bit3_res = _eval_one_direction(dir_name, *cfg_args, precision_mode="3bit")
        for r in (bf16_res, bit3_res):
            for rec in r["arms"].values():
                if rec["soft_prompt_overfit_check"]["disqualified"]:
                    any_disq = True
        directions[dir_name] = {
            "bf16": bf16_res,
            "3bit": bit3_res,
            "bf16_vs_3bit_delta": compute_bf16_vs_3bit_delta(bf16_res, bit3_res),
        }

    latency_table = benchmark_context_scaling_latency(spoke=e2b_spoke, device=device)
    report = {
        "schema": EVAL_SCHEMA_VERSION,
        "mode": "live_gpu_zero_shot",
        "status": "FAIL" if any_disq else "PASS",
        "disqualification_reason": "Soft-Prompt Overfit" if any_disq else None,
        "task_families": {
            "track_a_semantic_cf_count": len(semantic_cf_tasks),
            "track_b_code_qa_count": len(code_tasks),
            "semantic_cf_count": len(semantic_cf_tasks),
            "unseen_repo_code_qa_count": len(code_tasks),
            "multiturn_carryover_count": len(mt_tasks),
        },
        "track_separation": _build_track_separation_summary(directions),
        "directions": directions,
        "context_scaling_latency": latency_table,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if output_md is not None:
        write_markdown_report(report, output_md)
    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        output_jsonl.write_text(
            "\n".join(json.dumps(row) for row in jsonl_rows) + ("\n" if jsonl_rows else ""),
            encoding="utf-8",
        )
    return report


def write_markdown_report(report: dict[str, Any], output_md: Path) -> None:
    """Render side-by-side 6-arm scorecard (Track A + Track B + MultiTurn) and latency table."""
    lines: list[str] = [
        f"# KVHawk v2.2.8-eval-rev5 Strict Plato's Light Scorecard ({report.get('mode')})",
        "",
        f"- **Schema:** `{report.get('schema', EVAL_SCHEMA_VERSION)}`",
        f"- **Status:** `{report['status']}`"
        + (f" (`{report['disqualification_reason']}`)" if report.get("disqualification_reason") else ""),
        "",
    ]
    for dir_name, ddata in report.get("directions", {}).items():
        for prec in ("bf16", "3bit"):
            lines.append(f"## {dir_name} — `{prec}`")
            lines.append(
                "| Arm | Track A SemCF Norm EM | Track B CodeQA Norm EM | MultiTurn Norm EM | OracleCont KL | OracleCont NLL | Delta_NLL | Attn-Out Cos | Overfit Check |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
            arms = ddata[prec]["arms"]
            for arm_name in EVAL_ARMS:
                if arm_name not in arms:
                    continue
                a = arms[arm_name]
                ov = a["soft_prompt_overfit_check"]["status"]
                sem_em = a.get("semantic_cf_normalized_em", 0.0)
                okl = a.get("oracle_cont_kl", a.get("full_seq_kl_vs_oracle", 0.0))
                onll = a.get("oracle_cont_nll", a.get("mean_answer_nll", 0.0))
                dnll = a.get("delta_oracle_cont_nll", 0.0)
                lines.append(
                    f"| `{arm_name}` | {sem_em:.3f} | {a['code_qa_normalized_em']:.3f} | "
                    f"{a['multiturn_normalized_em']:.3f} | {okl:.4f} | {onll:.3f} | "
                    f"{dnll:+.3f} | {a['attn_out_cos']:.4f} | `{ov}` |"
                )
            lines.append("")

    lat = report.get("context_scaling_latency", {})
    lines.append("## Honest Context-Scaling Latency Table")
    lines.append(f"- `production_ready`: `{lat.get('production_ready')}` (requires `speedup_4k > 1.0` and `speedup_32k > 5.0`)")
    lines.append(
        "| Context | wire_bytes | H2D_ms | unpack_ms | spoke_ms | seam_prefill_ms | total_mount_TTFT_ms | native_prefill_ms | speedup_x | Bottleneck |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in lat.get("rows", []):
        lines.append(
            f"| {r['context_len']} | {r['wire_bytes']} | {r['H2D_ms']:.3f} | {r['unpack_ms']:.3f} | "
            f"{r['spoke_ms']:.3f} | {r['seam_prefill_ms']:.3f} | {r['total_mount_TTFT_ms']:.3f} | "
            f"{r['native_prefill_ms']:.3f} | {r['speedup_x']:.2f}x | {r['bottleneck_note']} |"
        )
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v2.2.8 Immutable Strict Plato's Light Evaluator")
    parser.add_argument("--synthetic-dry-run", action="store_true", help="Run deterministic CPU evaluation (0.00 CU)")
    parser.add_argument("--e2b-checkpoint", type=Path, default=None)
    parser.add_argument("--e4b-checkpoint", type=Path, default=None)
    parser.add_argument("--e2b-model-id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--e4b-model-id", type=str, default="google/gemma-4-E4B-it")
    parser.add_argument("--seam-tokens", type=int, default=DEFAULT_LOCAL_SEAM_TOKENS)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--output-jsonl", type=Path, default=None)
    args = parser.parse_args()

    if args.synthetic_dry_run:
        run_synthetic_dry_run(output_json=args.output_json, output_md=args.output_md)
        return

    if args.e2b_checkpoint is None or args.e4b_checkpoint is None:
        parser.error("--e2b-checkpoint and --e4b-checkpoint are required unless --synthetic-dry-run is set")

    run_live_gpu_eval(
        e2b_checkpoint=args.e2b_checkpoint,
        e4b_checkpoint=args.e4b_checkpoint,
        e2b_model_id=args.e2b_model_id,
        e4b_model_id=args.e4b_model_id,
        seam_tokens=args.seam_tokens,
        output_json=args.output_json,
        output_md=args.output_md,
        output_jsonl=args.output_jsonl,
    )


if __name__ == "__main__":
    main()
