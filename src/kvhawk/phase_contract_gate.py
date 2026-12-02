"""Fast Deterministic (α, β, γ) Verification, Rollback & Blackboard Gate for KVHawk (v0.4.1).

Adapted from verifiable phase-contract gating (cf. arXiv:2610.22448) with zero Lean 4
latency and Zero-PyTorch CPU execution:

- **γ (`gamma_sanitize_rust`)**: Pre-write deterministic sanitizer rejecting `unsafe`,
  `extern "C"`, missing `#![forbid(unsafe_code)]`, unclosed code fences, unbalanced
  delimiters, or immutable test-harness edits BEFORE any write touches `.kvlayer`.
- **β (`BetaMonotonicController`)**: Lexicographic monotonic high-water mark controller
  scoring `(forbid_unsafe_ok, cargo_check_ok, diff_passed, clippy_ok)` with immediate
  O(1) `rollback_kvlayer()` on regression and compact targeted repair delta prompts.
- **α (`AlphaBlackboardPromoter` + `SharedKVLayerBlackboard`)**: Strict full-green
  promotion gate writing verified Rust idioms and resolved C-macro/struct contracts
  into a shared, disk-persisted, tenant-salt-aware `rusthawk_exp.kvlayer` blackboard.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .kv_context_api import (
    _UNSET,
    KVBlock,
    KVContextSession,
    TenantIsolationError,
    _tenant_fingerprint,
    _tokenize_lexical,
    compute_block_hash,
    make_kv_block,
)
from .layers import KVLAYER_SCHEMA, compute_layer_digest
from .mmap_store import safe_replace

BLACKBOARD_SCHEMA = "kvhawk.rusthawk_exp.kvlayer/v1"

_FENCE_LINE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})[ \t]*([A-Za-z0-9_+-]*)[ \t]*$")
_FORBID_UNSAFE_RE = re.compile(r"#!\s*\[\s*forbid\s*\(\s*unsafe_code\s*\)\s*\]")
_ALLOW_UNSAFE_RE = re.compile(r"#!?\s*\[[^\]]*\b(?:allow|expect)\s*\([^)]*\bunsafe_code\b")
_UNSAFE_BLOCK_RE = re.compile(r"\bunsafe\s*\{")
_UNSAFE_FN_RE = re.compile(r"\bunsafe\s+(?:(?:async|const|extern(?:\s+\"[^\"]*\")?)\s+)*fn\b")
_UNSAFE_IMPL_RE = re.compile(r"\bunsafe\s+impl\b")
_UNSAFE_TRAIT_RE = re.compile(r"\bunsafe\s+trait\b")
_UNSAFE_EXTERN_RE = re.compile(r"\bunsafe\s+extern\b")
_UNSAFE_ANY_RE = re.compile(r"\bunsafe\b")

_IMMUTABLE_HARNESS_RE = re.compile(
    r"(?:^|[\\/:\s\"'`])(?:diff_harness(?:\.[A-Za-z0-9_]+)?|Cargo\.toml|golden(?:[_/-][A-Za-z0-9_.-]+|\.[A-Za-z0-9_]+)?)(?:$|[\\/:\s\"'`,)])",
    re.IGNORECASE,
)
_FILE_EDIT_HEADER_RE = re.compile(
    r"^(?:(?:\+\+\+|---)\s+(?:[ab]/)?|diff\s+--git\s+a/|(?://|#|/\*)\s*(?:FILE|PATH)\s*:|(?:FILE|PATH)\s*:|\*\*\*\s*(?:Update|Add|Delete)\s+File\s*:|#{1,6}\s+|\*\*)(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
_RUST_HARNESS_DIRECTIVE_RE = re.compile(
    r"(?:\binclude(?:_str|_bytes)?!\s*\(\s*\"([^\"]+)\"\s*\)|#\[\s*path\s*=\s*\"([^\"]+)\"\s*\])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GammaVerdict:
    """Result of pre-write deterministic γ sanitization."""

    ok: bool
    violations: tuple[str, ...]
    sanitized_code: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": list(self.violations),
            "sanitized_code": self.sanitized_code,
            "details": dict(self.details),
        }


def _extract_fenced_code(raw_text: str) -> tuple[str, bool, int]:
    """Extract code from markdown fences using CommonMark opening/closing rules.

    A closing fence must use the same fence character, at least as many characters,
    and carry NO info string (so a second opening fence like ```` ```rust ```` cannot
    masquerade as a closing fence for a truncated block).

    Returns ``(code, fence_ok, fence_marker_count)``.
    """
    lines = raw_text.splitlines()
    in_fence = False
    open_char = ""
    open_len = 0
    open_lang = ""
    open_line = -1
    marker_count = 0
    blocks: list[tuple[str, str]] = []

    for idx, line in enumerate(lines):
        m = _FENCE_LINE_RE.match(line)
        if not m:
            continue
        marker = m.group(1)
        lang = (m.group(2) or "").strip().lower()
        if not in_fence:
            in_fence = True
            open_char = marker[0]
            open_len = len(marker)
            open_lang = lang
            open_line = idx
            marker_count += 1
        else:
            # Valid closing fence: same char, length >= open_len, empty info string
            if marker[0] == open_char and len(marker) >= open_len and lang == "":
                blocks.append((open_lang, "\n".join(lines[open_line + 1 : idx])))
                in_fence = False
                open_char = ""
                open_len = 0
                open_lang = ""
                open_line = -1
                marker_count += 1
            else:
                # A second opening fence inside an unclosed block indicates truncation
                return raw_text, False, marker_count + 1

    if in_fence:
        return raw_text, False, marker_count

    if marker_count == 0:
        # Also catch inline dangling triple backticks that aren't standalone lines
        if "```" in raw_text:
            count = raw_text.count("```")
            if count % 2 != 0:
                return raw_text, False, count
        return raw_text, True, 0

    rust_blocks = [code for lang, code in blocks if lang in ("", "rust", "rs")]
    if not rust_blocks:
        rust_blocks = [blocks[0][1]]
    return "\n\n".join(rust_blocks), True, marker_count


def _scan_rust_lexemes(code: str) -> tuple[str, str, dict[str, Any]]:
    """Single-pass Rust lexical scanner stripping comments/strings while checking delimiters and FFI.

    Properly distinguishes Rust lifetimes (``'a``, ``'static``) from char literals
    (``'x'``, ``'\\n'``, ``b'{'``), handles nested ``/* /* */ */`` block comments, and
    handles raw string literals ``r#"..."#``.

    Returns ``(stripped_all, stripped_top_level, scan_meta)``.
    """
    n = len(code)
    i = 0
    out: list[str] = []
    top_out: list[str] = []
    brace_depth = 0
    paren_depth = 0
    bracket_depth = 0
    brace_underflow = False
    paren_underflow = False
    bracket_underflow = False
    unclosed_comment = False
    unclosed_string = False
    has_extern_c = False

    def _emit(text: str) -> None:
        out.append(text)
        if brace_depth == 0:
            top_out.append(text)
        else:
            top_out.append("".join("\n" if c == "\n" else " " for c in text))

    def _is_ident_char(ch: str) -> bool:
        return ch.isalnum() or ch == "_"

    def _skip_ws_and_comments(pos: int) -> int:
        while pos < n:
            if code[pos].isspace():
                pos += 1
            elif pos + 1 < n and code[pos : pos + 2] == "//":
                nl = code.find("\n", pos + 2)
                pos = n if nl == -1 else nl + 1
            elif pos + 1 < n and code[pos : pos + 2] == "/*":
                depth = 1
                pos += 2
                while pos < n and depth > 0:
                    if pos + 1 < n and code[pos : pos + 2] == "/*":
                        depth += 1
                        pos += 2
                    elif pos + 1 < n and code[pos : pos + 2] == "*/":
                        depth -= 1
                        pos += 2
                    else:
                        pos += 1
            else:
                break
        return pos

    while i < n:
        ch = code[i]

        # Line comment
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            nl = code.find("\n", i + 2)
            end = n if nl == -1 else nl
            _emit(" " * (end - i))
            i = end
            continue

        # Nested block comment
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            depth = 1
            start = i
            i += 2
            while i < n and depth > 0:
                if i + 1 < n and code[i : i + 2] == "/*":
                    depth += 1
                    i += 2
                elif i + 1 < n and code[i : i + 2] == "*/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            if depth != 0:
                unclosed_comment = True
            _emit("".join("\n" if c == "\n" else " " for c in code[start:i]))
            continue

        # Raw string literals: r"...", r#"..."#, br#"..."#, cr#"..."#
        raw_prefix = 0
        if ch == "r" and (i == 0 or not _is_ident_char(code[i - 1])):
            raw_prefix = 1
        elif ch in ("b", "c") and i + 1 < n and code[i + 1] == "r" and (i == 0 or not _is_ident_char(code[i - 1])):
            raw_prefix = 2
        if raw_prefix > 0:
            j = i + raw_prefix
            hashes = 0
            while j < n and code[j] == "#":
                hashes += 1
                j += 1
            if j < n and code[j] == '"':
                start = i
                j += 1
                closing = '"' + ("#" * hashes)
                end_pos = code.find(closing, j)
                if end_pos == -1:
                    unclosed_string = True
                    _emit(" " * (n - start))
                    i = n
                else:
                    end_pos += len(closing)
                    _emit("".join("\n" if c == "\n" else " " for c in code[start:end_pos]))
                    i = end_pos
                continue

        # Normal / byte / C string literal
        if ch == '"' or (
            ch in ("b", "c") and i + 1 < n and code[i + 1] == '"' and (i == 0 or not _is_ident_char(code[i - 1]))
        ):
            start = i
            if ch != '"':
                i += 1
            i += 1  # skip opening quote
            closed = False
            while i < n:
                if code[i] == "\\":
                    i += 2
                    continue
                if code[i] == '"':
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                unclosed_string = True
            _emit("".join("\n" if c == "\n" else " " for c in code[start:i]))
            continue

        # Byte char literal b'x' or char literal 'x' / '\n' / '\u{...}' (NOT Rust lifetime 'a)
        is_byte_char = (
            ch == "b" and i + 1 < n and code[i + 1] == "'" and (i == 0 or not _is_ident_char(code[i - 1]))
        )
        if ch == "'" or is_byte_char:
            start = i
            q = i + 1 if is_byte_char else i
            if q + 2 < n and code[q + 1] == "\\":
                # Escaped char literal (skip escaped character at q + 2, e.g. '\'' or '\\' or '\u{7b}')
                j = q + 3
                while j < n and code[j] not in ("'", "\n", "\r"):
                    j += 1
                if j < n and code[j] == "'":
                    j += 1
                    _emit(" " * (j - start))
                    i = j
                    continue
            elif q + 2 < n and code[q + 2] == "'" and code[q + 1] not in ("\n", "\r", "'"):
                # Single char literal like '{' or 'a'
                j = q + 3
                _emit(" " * (j - start))
                i = j
                continue
            # Otherwise it's a Rust lifetime ('a, 'static, '_) — keep it as code!

        # Check foreign ABI `extern "<ABI>"` (anything other than native "Rust") or bare `extern {`
        if code.startswith("extern", i):
            prev_ok = i == 0 or not _is_ident_char(code[i - 1])
            next_idx = i + 6
            next_ok = next_idx >= n or not _is_ident_char(code[next_idx])
            if prev_ok and next_ok:
                probe = _skip_ws_and_comments(next_idx)
                if probe < n and code[probe] == '"':
                    q_end = probe + 1
                    while q_end < n:
                        if code[q_end] == "\\":
                            q_end += 2
                            continue
                        if code[q_end] == '"':
                            break
                        q_end += 1
                    if q_end < n and code[q_end] == '"':
                        abi = code[probe + 1 : q_end].strip()
                        if abi != "Rust":
                            has_extern_c = True
                elif probe < n and code[probe] == "{":
                    # Bare `extern { ... }` block defaults to C ABI in Rust
                    has_extern_c = True

        # Delimiter balance tracking
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth < 0:
                brace_underflow = True
        elif ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth -= 1
            if paren_depth < 0:
                paren_underflow = True
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth -= 1
            if bracket_depth < 0:
                bracket_underflow = True

        _emit(ch)
        i += 1

    stripped = "".join(out)
    top_level_stripped = "".join(top_out)
    meta = {
        "brace_depth": brace_depth,
        "paren_depth": paren_depth,
        "bracket_depth": bracket_depth,
        "brace_underflow": brace_underflow,
        "paren_underflow": paren_underflow,
        "bracket_underflow": bracket_underflow,
        "unclosed_comment": unclosed_comment,
        "unclosed_string": unclosed_string,
        "has_extern_c": has_extern_c,
    }
    return stripped, top_level_stripped, meta


def _detect_immutable_harness_edit(raw_text: str, target_path: str | None) -> list[str]:
    hits: list[str] = []
    if target_path and _IMMUTABLE_HARNESS_RE.search(str(target_path)):
        hits.append(f"target_path:{target_path}")
    for m in _FILE_EDIT_HEADER_RE.finditer(raw_text or ""):
        header_target = m.group(1).strip()
        if _IMMUTABLE_HARNESS_RE.search(header_target):
            hits.append(f"header:{header_target}")
    for m in _RUST_HARNESS_DIRECTIVE_RE.finditer(raw_text or ""):
        directive_target = (m.group(1) or m.group(2) or "").strip()
        if directive_target and _IMMUTABLE_HARNESS_RE.search(directive_target):
            hits.append(f"directive:{directive_target}")
    return hits


def gamma_sanitize_rust(
    candidate_code: str,
    *,
    target_path: str | None = None,
    require_forbid_unsafe: bool = True,
) -> GammaVerdict:
    """γ pre-write sanitizer for Rust candidates before any `.kvlayer` write.

    Deterministically rejects:
    - `unsafe` blocks, functions, impls, traits, extern blocks, or `#[allow(unsafe_code)]` / `cfg_attr(..., allow(unsafe_code))`
    - `extern "C"` (and any non-`"Rust"` FFI ABI or bare `extern { ... }` block)
    - Missing crate-root `#![forbid(unsafe_code)]`
    - Truncated/unclosed code fences or unbalanced braces/parens/brackets
    - Attempts to edit or include immutable test harnesses (`diff_harness`, `Cargo.toml`, `golden` vectors)
    """
    raw = str(candidate_code or "")
    violations: list[str] = []
    details: dict[str, Any] = {}

    harness_hits = _detect_immutable_harness_edit(raw, target_path)
    if harness_hits:
        violations.append("immutable_harness_edit")
        details["immutable_harness_hits"] = harness_hits

    sanitized, fence_ok, fence_count = _extract_fenced_code(raw)
    details["fence_marker_count"] = fence_count
    if not fence_ok:
        violations.append("unclosed_code_fence")

    sanitized_clean = sanitized.strip()
    if not sanitized_clean:
        violations.append("empty_candidate")
        return GammaVerdict(ok=False, violations=tuple(violations), sanitized_code="", details=details)

    stripped, top_level_stripped, scan_meta = _scan_rust_lexemes(sanitized_clean)
    details["scan"] = scan_meta

    if scan_meta["unclosed_comment"] or scan_meta["unclosed_string"]:
        violations.append("unclosed_literal_or_comment")
    if scan_meta["brace_depth"] != 0 or scan_meta["brace_underflow"]:
        violations.append("unbalanced_braces")
    if scan_meta["paren_depth"] != 0 or scan_meta["paren_underflow"]:
        violations.append("unbalanced_parens")
    if scan_meta["bracket_depth"] != 0 or scan_meta["bracket_underflow"]:
        violations.append("unbalanced_brackets")

    if require_forbid_unsafe and not _FORBID_UNSAFE_RE.search(top_level_stripped):
        violations.append("missing_forbid_unsafe_code")

    if _ALLOW_UNSAFE_RE.search(stripped):
        violations.append("allow_unsafe_code_override")

    unsafe_specific = False
    if _UNSAFE_BLOCK_RE.search(stripped):
        violations.append("unsafe_block")
        unsafe_specific = True
    if _UNSAFE_FN_RE.search(stripped):
        violations.append("unsafe_fn")
        unsafe_specific = True
    if _UNSAFE_IMPL_RE.search(stripped):
        violations.append("unsafe_impl")
        unsafe_specific = True
    if _UNSAFE_TRAIT_RE.search(stripped):
        violations.append("unsafe_trait")
        unsafe_specific = True
    if _UNSAFE_EXTERN_RE.search(stripped):
        violations.append("unsafe_extern")
        unsafe_specific = True
    if not unsafe_specific and _UNSAFE_ANY_RE.search(stripped):
        violations.append("unsafe_keyword")

    if scan_meta["has_extern_c"]:
        violations.append("extern_c_ffi")

    # Preserve deterministic deduplicated order
    dedup_violations = tuple(dict.fromkeys(violations))
    return GammaVerdict(
        ok=len(dedup_violations) == 0,
        violations=dedup_violations,
        sanitized_code=sanitized_clean if len(dedup_violations) == 0 else "",
        details=details,
    )


# ----------------------------------------------------------------------
# β Monotonic Checkpoint & O(1) Rollback Controller
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class BetaScore:
    """Lexicographic β verification score `(forbid_unsafe, cargo_check, diff_passed, clippy)`."""

    forbid_unsafe_ok: bool
    cargo_check_ok: bool
    diff_passed: int
    diff_total: int
    clippy_ok: bool

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (
            int(bool(self.forbid_unsafe_ok)),
            int(bool(self.cargo_check_ok)),
            max(0, int(self.diff_passed)),
            int(bool(self.clippy_ok)),
        )

    @property
    def diff_ratio(self) -> float:
        if self.diff_total <= 0:
            return 0.0
        return max(0.0, min(1.0, float(self.diff_passed) / float(self.diff_total)))

    def comparison_key(self) -> tuple[int, int, int, int, float]:
        return (*self.as_tuple(), round(self.diff_ratio, 6))

    def is_full_green(self) -> bool:
        return bool(
            self.forbid_unsafe_ok
            and self.cargo_check_ok
            and self.clippy_ok
            and self.diff_total > 0
            and self.diff_passed == self.diff_total
        )

    def dense_reward(self) -> float:
        """Strictly monotonic dense scalar reward in [0.0, 1.0] aligned with lexicographic β order."""
        if not self.forbid_unsafe_ok:
            return 0.0
        if not self.cargo_check_ok:
            return 0.05
        if self.diff_total <= 0:
            return 0.16 if self.clippy_ok else 0.15
        passed = max(0, min(int(self.diff_passed), int(self.diff_total)))
        if passed == self.diff_total:
            return 1.0 if self.clippy_ok else 0.90
        step = 0.75 / float(self.diff_total)
        base = 0.15 + step * float(passed)
        clippy_bonus = (0.25 * step) if self.clippy_ok else 0.0
        return round(min(0.899999999, base + clippy_bonus), 9)

    def to_dict(self) -> dict[str, Any]:
        return {
            "forbid_unsafe_ok": bool(self.forbid_unsafe_ok),
            "cargo_check_ok": bool(self.cargo_check_ok),
            "diff_passed": int(self.diff_passed),
            "diff_total": int(self.diff_total),
            "clippy_ok": bool(self.clippy_ok),
            "lexicographic_tuple": list(self.as_tuple()),
            "diff_ratio": round(self.diff_ratio, 6),
            "full_green": self.is_full_green(),
            "dense_reward": self.dense_reward(),
        }


@dataclass(frozen=True)
class CandidateVerification:
    """Verification outcome of one candidate translation/edit attempt."""

    attempt_id: str
    code: str
    forbid_unsafe_ok: bool
    cargo_check_ok: bool
    diff_passed: int
    diff_total: int
    clippy_ok: bool
    target_path: str | None = None
    compiler_diagnostics: tuple[str, ...] = ()
    clippy_diagnostics: tuple[str, ...] = ()
    failing_diff_vectors: tuple[dict[str, Any] | str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def score(self, *, gamma_ok: bool = True) -> BetaScore:
        return BetaScore(
            forbid_unsafe_ok=bool(self.forbid_unsafe_ok and gamma_ok),
            cargo_check_ok=bool(self.cargo_check_ok and gamma_ok),
            diff_passed=int(self.diff_passed) if (self.cargo_check_ok and gamma_ok) else 0,
            diff_total=int(self.diff_total),
            clippy_ok=bool(self.clippy_ok and self.cargo_check_ok and gamma_ok),
        )


@dataclass(frozen=True)
class BetaDecision:
    """Decision produced by `BetaMonotonicController.evaluate_attempt`."""

    attempt_id: str
    module_id: str
    gamma_verdict: GammaVerdict
    score: BetaScore
    accepted: bool
    improved: bool
    rolled_back: bool
    full_green: bool
    checkpoint_id: str | None
    best_attempt_id: str | None
    best_score: BetaScore | None
    recomputed_tokens: int
    repair_mode: str
    repair_delta_prompt: str
    dense_reward: float
    rollback_result: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "module_id": self.module_id,
            "gamma_verdict": self.gamma_verdict.to_dict(),
            "score": self.score.to_dict(),
            "accepted": self.accepted,
            "improved": self.improved,
            "rolled_back": self.rolled_back,
            "full_green": self.full_green,
            "checkpoint_id": self.checkpoint_id,
            "best_attempt_id": self.best_attempt_id,
            "best_score": self.best_score.to_dict() if self.best_score else None,
            "recomputed_tokens": self.recomputed_tokens,
            "repair_mode": self.repair_mode,
            "repair_delta_prompt": self.repair_delta_prompt,
            "dense_reward": self.dense_reward,
            "rollback_result": dict(self.rollback_result) if self.rollback_result else None,
        }


def _format_vector_line(vec: dict[str, Any] | str) -> str:
    if isinstance(vec, str):
        return f"- {vec.strip()}"
    vid = vec.get("id") or vec.get("vector_id") or vec.get("case") or "vector"
    parts = [f"id={vid}"]
    for key in ("input", "expected", "actual", "reason"):
        if key in vec and vec[key] is not None:
            parts.append(f"{key}={vec[key]}")
    return "- " + " | ".join(parts)


def _build_targeted_repair_prompt(
    module_id: str,
    anchor: CandidateVerification,
    anchor_score: BetaScore,
    *,
    rolled_back_from: CandidateVerification | None = None,
    rolled_back_score: BetaScore | None = None,
    max_items: int = 8,
) -> tuple[str, str]:
    """Build a compact targeted repair delta prompt containing ONLY the failing delta."""
    if anchor_score.is_full_green():
        return "none", ""

    header_lines = [
        f"[KVHawk β-Gate Targeted Repair | module={module_id} | anchor={anchor.attempt_id} | "
        f"score={anchor_score.as_tuple()} diff={anchor_score.diff_passed}/{anchor_score.diff_total}]"
    ]
    if rolled_back_from is not None and rolled_back_score is not None:
        header_lines.append(
            f"Rolled back regressed attempt {rolled_back_from.attempt_id} "
            f"(score={rolled_back_score.as_tuple()}, diff={rolled_back_score.diff_passed}/{rolled_back_score.diff_total}) "
            f"to high-water mark {anchor.attempt_id} in O(1)."
        )
        if not rolled_back_score.cargo_check_ok and rolled_back_from.compiler_diagnostics:
            first_err = str(rolled_back_from.compiler_diagnostics[0]).strip()
            header_lines.append(f"Avoid repeating compile regression: {first_err}")

    # 0. Anchor violates forbid_unsafe_ok -> unsafe/forbid diagnostics ONLY
    if not anchor_score.forbid_unsafe_ok:
        diags = [str(d).strip() for d in anchor.compiler_diagnostics if str(d).strip()][:max_items]
        body = ["Remove all unsafe code and restore crate-root #![forbid(unsafe_code)]:"]
        body.extend(f"- {d}" for d in (diags or ["forbid(unsafe_code) gate failed"]))
        return "forbid_unsafe_only", "\n".join(header_lines + body)

    # 1. Anchor does not compile -> compiler diagnostics ONLY
    if not anchor_score.cargo_check_ok:
        diags = [str(d).strip() for d in anchor.compiler_diagnostics if str(d).strip()][:max_items]
        body = ["Fix ONLY these compiler errors without introducing unsafe code:"]
        body.extend(f"- {d}" for d in (diags or ["cargo check failed (no diagnostic text supplied)"]))
        return "compiler_only", "\n".join(header_lines + body)

    # 2. Anchor compiles but has failing diff vectors -> failing diff vectors ONLY
    if anchor_score.diff_total > 0 and anchor_score.diff_passed < anchor_score.diff_total:
        vecs = list(anchor.failing_diff_vectors)[:max_items]
        remaining = anchor_score.diff_total - anchor_score.diff_passed
        body = [
            f"Preserve all {anchor_score.diff_passed}/{anchor_score.diff_total} passing vectors. "
            f"Fix ONLY the {remaining} failing diff vector(s):"
        ]
        if vecs:
            body.extend(_format_vector_line(v) for v in vecs)
        else:
            body.append(f"- {remaining} diff_harness vector(s) mismatched.")
        return "diff_vectors_only", "\n".join(header_lines + body)

    # 3. Anchor compiles AND passes 100% diff parity, only clippy failed -> clippy diagnostics ONLY
    if not anchor_score.clippy_ok:
        diags = [str(d).strip() for d in anchor.clippy_diagnostics if str(d).strip()][:max_items]
        body = [
            f"All {anchor_score.diff_passed}/{anchor_score.diff_total} diff vectors PASS. "
            "Do NOT alter algorithmic behavior; fix ONLY these clippy -D warnings:"
        ]
        body.extend(f"- {d}" for d in (diags or ["cargo clippy -D warnings failed (no diagnostic text supplied)"]))
        return "clippy_only", "\n".join(header_lines + body)

    return "none", ""


class BetaMonotonicController:
    """Monotonic β high-water-mark controller backed by a Pre-RoPE `KVContextSession`.

    - Runs γ pre-write sanitization before any `.kvlayer` mutation.
    - Commits strictly improving attempts to scoped `.kvlayer` checkpoints.
    - Immediately executes O(1) `rollback_kvlayer()` on any lexicographic regression
      and emits a compact targeted repair delta prompt anchored to the high-water mark.
    """

    def __init__(
        self,
        session: KVContextSession,
        module_id: str,
        *,
        layer_id: str | None = None,
        tenant_salt: str | None = _UNSET,
    ) -> None:
        self.session = session
        self.module_id = str(module_id).strip()
        if not self.module_id:
            raise ValueError("module_id must be non-empty")
        self.layer_id = layer_id or f"beta::{self.module_id}"
        self.tenant_salt = tenant_salt

        self.best_score: BetaScore | None = None
        self.best_checkpoint_id: str | None = None
        self.best_attempt_id: str | None = None
        self.best_verification: CandidateVerification | None = None
        self.best_code: str = ""
        self.history: list[BetaDecision] = []

    def evaluate_attempt(self, candidate: CandidateVerification) -> BetaDecision:
        """Run γ -> β verification, committing new high-water marks or rolling back in O(1)."""
        gamma = gamma_sanitize_rust(candidate.code, target_path=candidate.target_path)
        if not gamma.ok:
            score = BetaScore(
                forbid_unsafe_ok=False,
                cargo_check_ok=False,
                diff_passed=0,
                diff_total=int(candidate.diff_total),
                clippy_ok=False,
            )
            prompt = (
                f"[KVHawk γ-Gate Rejected BEFORE .kvlayer Write | module={self.module_id} | "
                f"attempt={candidate.attempt_id}]\n"
                "Fix ONLY these pre-write contract violations:\n"
                + "\n".join(f"- {v}" for v in gamma.violations)
            )
            decision = BetaDecision(
                attempt_id=candidate.attempt_id,
                module_id=self.module_id,
                gamma_verdict=gamma,
                score=score,
                accepted=False,
                improved=False,
                rolled_back=False,
                full_green=False,
                checkpoint_id=self.best_checkpoint_id,
                best_attempt_id=self.best_attempt_id,
                best_score=self.best_score,
                recomputed_tokens=self.session.verify_invariants().recomputed_tokens,
                repair_mode="gamma_violations",
                repair_delta_prompt=prompt,
                dense_reward=score.dense_reward(),
                rollback_result=None,
            )
            self.history.append(decision)
            return decision

        score = candidate.score(gamma_ok=True)
        ckpt_name = f"beta::{self.module_id}::{candidate.attempt_id}"
        block_payload = [
            {
                "block_id": f"{self.module_id}::code::{candidate.attempt_id}",
                "text": gamma.sanitized_code,
                "metadata": {
                    "module_id": self.module_id,
                    "attempt_id": candidate.attempt_id,
                    "beta_tuple": list(score.as_tuple()),
                    "diff_passed": score.diff_passed,
                    "diff_total": score.diff_total,
                    **dict(candidate.metadata),
                },
            }
        ]

        is_improvement = (
            self.best_score is None or score.comparison_key() > self.best_score.comparison_key()
        )

        if is_improvement:
            unique_ckpt = ckpt_name
            suffix_idx = 2
            while unique_ckpt in self.session._checkpoints:
                unique_ckpt = f"{ckpt_name}#{suffix_idx}"
                suffix_idx += 1
            mount_res = self.session.mount_kvlayer(
                self.layer_id,
                block_payload,
                metadata={
                    "module_id": self.module_id,
                    "attempt_id": candidate.attempt_id,
                    "beta_score": score.to_dict(),
                },
                tenant_salt=self.tenant_salt,
                checkpoint_id=unique_ckpt,
                scoped_checkpoint=True,
            )
            self.best_score = score
            self.best_checkpoint_id = mount_res["checkpoint_id"]
            self.best_attempt_id = candidate.attempt_id
            self.best_verification = candidate
            self.best_code = gamma.sanitized_code

            repair_mode, repair_prompt = _build_targeted_repair_prompt(
                self.module_id,
                candidate,
                score,
            )
            decision = BetaDecision(
                attempt_id=candidate.attempt_id,
                module_id=self.module_id,
                gamma_verdict=gamma,
                score=score,
                accepted=True,
                improved=True,
                rolled_back=False,
                full_green=score.is_full_green(),
                checkpoint_id=self.best_checkpoint_id,
                best_attempt_id=self.best_attempt_id,
                best_score=self.best_score,
                recomputed_tokens=mount_res["recomputed_tokens"],
                repair_mode=repair_mode,
                repair_delta_prompt=repair_prompt,
                dense_reward=score.dense_reward(),
                rollback_result=None,
            )
            self.history.append(decision)
            return decision

        # Regression or tie-without-improvement -> stage attempt into .kvlayer then immediately rollback in O(1)
        assert self.best_checkpoint_id is not None and self.best_verification is not None and self.best_score is not None
        self.session.mount_kvlayer(
            self.layer_id,
            block_payload,
            metadata={
                "module_id": self.module_id,
                "attempt_id": candidate.attempt_id,
                "status": "regressed_staging",
            },
            tenant_salt=self.tenant_salt,
            create_checkpoint=False,
        )
        rb_res = self.session.rollback_kvlayer(self.best_checkpoint_id)
        repair_mode, repair_prompt = _build_targeted_repair_prompt(
            self.module_id,
            self.best_verification,
            self.best_score,
            rolled_back_from=candidate,
            rolled_back_score=score,
        )
        decision = BetaDecision(
            attempt_id=candidate.attempt_id,
            module_id=self.module_id,
            gamma_verdict=gamma,
            score=score,
            accepted=False,
            improved=False,
            rolled_back=True,
            full_green=False,
            checkpoint_id=self.best_checkpoint_id,
            best_attempt_id=self.best_attempt_id,
            best_score=self.best_score,
            recomputed_tokens=rb_res["recomputed_tokens"],
            repair_mode=repair_mode,
            repair_delta_prompt=repair_prompt,
            dense_reward=score.dense_reward(),
            rollback_result=rb_res,
        )
        self.history.append(decision)
        return decision


# ----------------------------------------------------------------------
# α Full-Green Blackboard Promoter & Shared `rusthawk_exp.kvlayer`
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class BlackboardEntry:
    """Verified Rust idiom & resolved C-contract entry promoted into `rusthawk_exp.kvlayer`."""

    entry_id: str
    module_id: str
    domain: str
    rust_idioms: tuple[str, ...]
    c_contracts: tuple[str, ...]
    verified_code: str
    beta_score: dict[str, Any]
    entry_hash: str
    tenant_tag: str | None = None
    created_at_s: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "module_id": self.module_id,
            "domain": self.domain,
            "rust_idioms": list(self.rust_idioms),
            "c_contracts": list(self.c_contracts),
            "verified_code": self.verified_code,
            "beta_score": dict(self.beta_score),
            "entry_hash": self.entry_hash,
            "tenant_tag": self.tenant_tag,
            "created_at_s": self.created_at_s,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BlackboardEntry:
        return cls(
            entry_id=str(data["entry_id"]),
            module_id=str(data["module_id"]),
            domain=str(data.get("domain", "general")),
            rust_idioms=tuple(str(x) for x in (data.get("rust_idioms") or ())),
            c_contracts=tuple(str(x) for x in (data.get("c_contracts") or ())),
            verified_code=str(data.get("verified_code", "")),
            beta_score=dict(data.get("beta_score") or {}),
            entry_hash=str(data["entry_hash"]),
            tenant_tag=data.get("tenant_tag"),
            created_at_s=float(data.get("created_at_s", 0.0)),
            metadata=dict(data.get("metadata") or {}),
        )


class SharedKVLayerBlackboard:
    """Disk-persisted, SHA-256-verified, tenant-salt-aware `rusthawk_exp.kvlayer` blackboard."""

    def __init__(
        self,
        storage_path: str | Path | None = None,
        *,
        layer_name: str = "rusthawk_exp.kvlayer",
        tenant_salt: str | None = None,
    ) -> None:
        self.storage_path = Path(storage_path) if storage_path is not None else None
        self.layer_name = str(layer_name)
        self._default_tenant_salt = tenant_salt
        self._entries: dict[str, BlackboardEntry] = {}
        self.content_sha256: str = ""

    def _effective_salt(self, tenant_salt: Any) -> str | None:
        return self._default_tenant_salt if tenant_salt is _UNSET else tenant_salt

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def _canonical_entry_payload(
        *,
        module_id: str,
        domain: str,
        rust_idioms: Sequence[str],
        c_contracts: Sequence[str],
        verified_code: str,
        beta_score: Mapping[str, Any],
    ) -> bytes:
        return json.dumps(
            {
                "module_id": str(module_id),
                "domain": str(domain),
                "rust_idioms": list(rust_idioms),
                "c_contracts": list(c_contracts),
                "verified_code": str(verified_code),
                "beta_score": dict(beta_score),
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")

    def add_entry(
        self,
        *,
        module_id: str,
        rust_idioms: Sequence[str],
        c_contracts: Sequence[str],
        verified_code: str,
        beta_score: BetaScore,
        domain: str = "general",
        metadata: Mapping[str, Any] | None = None,
        tenant_salt: str | None = _UNSET,
        entry_id: str | None = None,
    ) -> BlackboardEntry:
        mid = str(module_id or "").strip()
        if not mid:
            raise ValueError("module_id must be non-empty")
        eff_salt = self._effective_salt(tenant_salt)
        idioms_t = tuple(str(x).strip() for x in rust_idioms if str(x).strip())
        contracts_t = tuple(str(x).strip() for x in c_contracts if str(x).strip())
        score_dict = beta_score.to_dict()
        canonical_payload = self._canonical_entry_payload(
            module_id=mid,
            domain=str(domain),
            rust_idioms=idioms_t,
            c_contracts=contracts_t,
            verified_code=str(verified_code),
            beta_score=score_dict,
        )
        entry_hash = compute_block_hash(canonical_payload, tenant_salt=eff_salt)
        eid = entry_id or f"exp::{mid}::{entry_hash[:12]}"
        entry = BlackboardEntry(
            entry_id=eid,
            module_id=mid,
            domain=str(domain),
            rust_idioms=idioms_t,
            c_contracts=contracts_t,
            verified_code=str(verified_code),
            beta_score=score_dict,
            entry_hash=entry_hash,
            tenant_tag=_tenant_fingerprint(eff_salt),
            metadata=dict(metadata or {}),
        )
        self._entries[eid] = entry
        if self.storage_path is not None:
            self.save(self.storage_path)
        return entry

    def list_entries(
        self,
        *,
        domain: str | None = None,
        tenant_salt: str | None = _UNSET,
    ) -> list[BlackboardEntry]:
        eff_salt = self._effective_salt(tenant_salt)
        req_tag = _tenant_fingerprint(eff_salt)
        out: list[BlackboardEntry] = []
        for entry in self._entries.values():
            if entry.tenant_tag != req_tag:
                continue
            if domain is not None and entry.domain != domain:
                continue
            out.append(entry)
        return out

    def query(
        self,
        query: str,
        *,
        top_k: int = 5,
        domain: str | None = None,
        tenant_salt: str | None = _UNSET,
    ) -> list[BlackboardEntry]:
        """Lexically retrieve verified entries matching `query` within the caller's tenant boundary."""
        candidates = self.list_entries(domain=domain, tenant_salt=tenant_salt)
        if not candidates:
            return []
        q_tokens = set(_tokenize_lexical(query))
        q_lower = str(query or "").strip().lower()
        scored: list[tuple[float, int, BlackboardEntry]] = []
        for idx, entry in enumerate(candidates):
            blob = " ".join(
                [
                    entry.module_id,
                    entry.domain,
                    *entry.rust_idioms,
                    *entry.c_contracts,
                    entry.verified_code,
                ]
            )
            toks = _tokenize_lexical(blob)
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            score = sum(math.log1p(tf[qt]) for qt in q_tokens if qt in tf)
            if q_lower and q_lower in blob.lower():
                score += 2.0
            scored.append((score, -idx, entry))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        positive = [e for s, _, e in scored if s > 0.0]
        if positive:
            return positive[: max(1, int(top_k))]
        return [e for _, _, e in scored[: max(1, int(top_k))]]

    def to_kv_blocks(
        self,
        *,
        domain: str | None = None,
        tenant_salt: str | None = _UNSET,
    ) -> list[KVBlock]:
        """Export tenant-matching blackboard entries as Pre-RoPE `KVBlock`s for downstream modules."""
        eff_salt = self._effective_salt(tenant_salt)
        blocks: list[KVBlock] = []
        for entry in self.list_entries(domain=domain, tenant_salt=eff_salt):
            text = (
                f"// Verified module: {entry.module_id} (domain={entry.domain})\n"
                f"// Rust idioms: {'; '.join(entry.rust_idioms)}\n"
                f"// C contracts: {'; '.join(entry.c_contracts)}\n"
                f"{entry.verified_code}"
            )
            blocks.append(
                make_kv_block(
                    {
                        "block_id": entry.entry_id,
                        "text": text,
                        "metadata": {
                            "module_id": entry.module_id,
                            "domain": entry.domain,
                            "entry_hash": entry.entry_hash,
                            "source_layer": self.layer_name,
                        },
                    },
                    layer_origin=self.layer_name,
                    tenant_salt=eff_salt,
                )
            )
        return blocks

    def save(self, path: str | Path | None = None) -> dict[str, Any]:
        """Atomically persist the blackboard as a SHA-256-verified `.kvlayer` bundle or JSON file."""
        target = Path(path or self.storage_path or self.layer_name)
        payload = {
            "schema": BLACKBOARD_SCHEMA,
            "layer_name": self.layer_name,
            "entries": [e.to_dict() for e in self._entries.values()],
        }
        canonical_bytes = json.dumps(payload, sort_keys=True, indent=2).encode("utf-8")

        if target.suffix == ".json":
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(canonical_bytes).hexdigest()
            envelope = dict(payload)
            envelope["content_sha256"] = digest
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_text(json.dumps(envelope, sort_keys=True, indent=2), encoding="utf-8")
            safe_replace(tmp, target)
            self.content_sha256 = digest
            return {"ok": True, "path": str(target), "n_entries": len(self._entries), "content_sha256": digest}

        # Directory `.kvlayer` bundle with `blackboard.json` + `layer_manifest.json`
        target.mkdir(parents=True, exist_ok=True)
        bb_file = target / "blackboard.json"
        tmp_bb = target / "blackboard.json.tmp"
        tmp_bb.write_bytes(canonical_bytes)
        safe_replace(tmp_bb, bb_file)

        manifest_core = {
            "schema": KVLAYER_SCHEMA,
            "blackboard_schema": BLACKBOARD_SCHEMA,
            "name": self.layer_name,
            "mode": "experience_blackboard",
            "n_entries": len(self._entries),
            "entry_ids": list(self._entries.keys()),
        }
        digest = compute_layer_digest(manifest_core, target)
        manifest = dict(manifest_core)
        manifest["content_sha256"] = digest
        manifest_file = target / "layer_manifest.json"
        tmp_man = target / "layer_manifest.json.tmp"
        tmp_man.write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")
        safe_replace(tmp_man, manifest_file)
        self.content_sha256 = digest
        return {"ok": True, "path": str(target), "n_entries": len(self._entries), "content_sha256": digest}

    @classmethod
    def _verify_loaded_entry(cls, entry: BlackboardEntry, tenant_salt: str | None) -> None:
        hex_chars = frozenset("0123456789abcdef")
        if not isinstance(entry.entry_hash, str) or len(entry.entry_hash) != 64 or not all(
            c in hex_chars for c in entry.entry_hash
        ):
            raise ValueError(f"Invalid entry_hash format for blackboard entry {entry.entry_id!r}")
        if entry.tenant_tag == _tenant_fingerprint(tenant_salt):
            canonical_payload = cls._canonical_entry_payload(
                module_id=entry.module_id,
                domain=entry.domain,
                rust_idioms=entry.rust_idioms,
                c_contracts=entry.c_contracts,
                verified_code=entry.verified_code,
                beta_score=entry.beta_score,
            )
            recomputed = compute_block_hash(canonical_payload, tenant_salt=tenant_salt)
            if recomputed != entry.entry_hash:
                raise ValueError(
                    f"Blackboard entry_hash SHA-256 mismatch for {entry.entry_id!r}: "
                    f"expected {entry.entry_hash}, got {recomputed}"
                )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        verify: bool = True,
        tenant_salt: str | None = None,
    ) -> SharedKVLayerBlackboard:
        """Load and SHA-256-verify a persisted `rusthawk_exp.kvlayer` blackboard."""
        target = Path(path)
        if target.is_file():
            raw = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(raw, Mapping):
                raise ValueError(f"Blackboard JSON root must be an object: {target}")
            schema = raw.get("schema")
            if schema != BLACKBOARD_SCHEMA:
                raise ValueError(
                    f"Unsupported blackboard schema {schema!r} in {target}; expected {BLACKBOARD_SCHEMA!r}"
                )
            expected_sha = str(raw.get("content_sha256", ""))
            payload = {
                "schema": schema,
                "layer_name": raw.get("layer_name", target.name),
                "entries": raw.get("entries") or [],
            }
            actual_sha = hashlib.sha256(
                json.dumps(payload, sort_keys=True, indent=2).encode("utf-8")
            ).hexdigest()
            if verify and expected_sha != actual_sha:
                raise ValueError(
                    f"Blackboard SHA-256 verification failed for {target}: expected {expected_sha}, got {actual_sha}"
                )
            bb = cls(storage_path=target, layer_name=payload["layer_name"], tenant_salt=tenant_salt)
            bb.content_sha256 = actual_sha
            for item in payload["entries"]:
                entry = BlackboardEntry.from_dict(item)
                if verify:
                    cls._verify_loaded_entry(entry, tenant_salt)
                bb._entries[entry.entry_id] = entry
            return bb

        if not target.is_dir():
            raise FileNotFoundError(f"Blackboard path not found: {target}")
        manifest_file = target / "layer_manifest.json"
        bb_file = target / "blackboard.json"
        if not manifest_file.is_file() or not bb_file.is_file():
            raise FileNotFoundError(f"Incomplete .kvlayer blackboard bundle in {target}")

        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if not isinstance(manifest, Mapping) or manifest.get("schema") != KVLAYER_SCHEMA:
            raise ValueError(
                f"Unsupported .kvlayer manifest schema {manifest.get('schema') if isinstance(manifest, Mapping) else None!r} in {target}"
            )
        if manifest.get("blackboard_schema") != BLACKBOARD_SCHEMA:
            raise ValueError(
                f"Unsupported blackboard_schema {manifest.get('blackboard_schema')!r} in {target}"
            )
        expected_sha = str(manifest.get("content_sha256", ""))
        manifest_core = {k: v for k, v in manifest.items() if k != "content_sha256"}
        actual_sha = compute_layer_digest(manifest_core, target)
        if verify and expected_sha != actual_sha:
            raise ValueError(
                f"Blackboard .kvlayer SHA-256 verification failed for {target}: expected {expected_sha}, got {actual_sha}"
            )
        raw = json.loads(bb_file.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping) or raw.get("schema") != BLACKBOARD_SCHEMA:
            raise ValueError(
                f"Unsupported blackboard payload schema {raw.get('schema') if isinstance(raw, Mapping) else None!r} in {bb_file}"
            )
        bb = cls(
            storage_path=target,
            layer_name=str(raw.get("layer_name", manifest.get("name", "rusthawk_exp.kvlayer"))),
            tenant_salt=tenant_salt,
        )
        bb.content_sha256 = actual_sha
        for item in raw.get("entries") or ():
            entry = BlackboardEntry.from_dict(item)
            if verify:
                cls._verify_loaded_entry(entry, tenant_salt)
            bb._entries[entry.entry_id] = entry
        return bb


@dataclass(frozen=True)
class AlphaPromotionResult:
    """Outcome of an α promotion attempt into `rusthawk_exp.kvlayer`."""

    promoted: bool
    reason: str
    entry: BlackboardEntry | None = None
    missing_gates: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "reason": self.reason,
            "entry": self.entry.to_dict() if self.entry else None,
            "missing_gates": list(self.missing_gates),
        }


class AlphaBlackboardPromoter:
    """Strict α promotion gate into `rusthawk_exp.kvlayer`.

    Only full-green outputs (`forbid_unsafe + cargo_check + clippy -D warnings + 100% diff_harness parity`
    AND clean `gamma_sanitize_rust`) may promote verified Rust idioms and resolved C-macro/struct contracts.
    """

    def __init__(self, blackboard: SharedKVLayerBlackboard) -> None:
        self.blackboard = blackboard

    def promote(
        self,
        module_id: str,
        candidate: CandidateVerification,
        *,
        rust_idioms: Sequence[str] = (),
        c_contracts: Sequence[str] = (),
        domain: str = "general",
        metadata: Mapping[str, Any] | None = None,
        tenant_salt: str | None = _UNSET,
    ) -> AlphaPromotionResult:
        mid = str(module_id or "").strip()
        if not mid:
            raise ValueError("module_id must be non-empty")
        gamma = gamma_sanitize_rust(candidate.code, target_path=candidate.target_path)
        missing: list[str] = []
        if not gamma.ok:
            missing.append("gamma_sanitizer")
        if not candidate.forbid_unsafe_ok:
            missing.append("forbid_unsafe")
        if not candidate.cargo_check_ok:
            missing.append("cargo_check")
        if not candidate.clippy_ok:
            missing.append("clippy_deny_warnings")
        if candidate.diff_total <= 0 or candidate.diff_passed != candidate.diff_total:
            missing.append("diff_harness_100pct_parity")

        if missing:
            return AlphaPromotionResult(
                promoted=False,
                reason=f"Rejected non-green candidate for {mid}: failed gates {missing}",
                entry=None,
                missing_gates=tuple(missing),
            )

        score = candidate.score(gamma_ok=True)
        assert score.is_full_green()
        entry = self.blackboard.add_entry(
            module_id=mid,
            rust_idioms=rust_idioms,
            c_contracts=c_contracts,
            verified_code=gamma.sanitized_code,
            beta_score=score,
            domain=domain,
            metadata={
                "attempt_id": candidate.attempt_id,
                **dict(candidate.metadata),
                **dict(metadata or {}),
            },
            tenant_salt=tenant_salt,
        )
        return AlphaPromotionResult(
            promoted=True,
            reason="full_green_promoted",
            entry=entry,
            missing_gates=(),
        )


__all__ = [
    "BLACKBOARD_SCHEMA",
    "AlphaBlackboardPromoter",
    "AlphaPromotionResult",
    "BetaDecision",
    "BetaMonotonicController",
    "BetaScore",
    "BlackboardEntry",
    "CandidateVerification",
    "GammaVerdict",
    "SharedKVLayerBlackboard",
    "gamma_sanitize_rust",
]
