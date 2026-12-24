"""Outbound high-confidence secret detection and typed redaction (zero PyTorch, zero deps)."""
from __future__ import annotations

import os
import re
from typing import Any

_ENV_FALSE = frozenset({"0", "false", "no", "off", "disabled"})

_PLACEHOLDER_EXACT = frozenset({
    "",
    "none",
    "null",
    "nil",
    "true",
    "false",
    "changeme",
    "change_me",
    "change-me",
    "placeholder",
    "example",
    "sample",
    "dummy",
    "test",
    "testing",
    "todo",
    "tbd",
    "redacted",
    "replace_me",
    "replace-me",
    "insert_here",
    "your_key_here",
    "your_api_key",
    "your-api-key",
    "your_token_here",
    "your_secret_here",
    "not_set",
    "unset",
})


def scrub_secrets_enabled(explicit: bool | None = None) -> bool:
    """Return True if outbound secret scrubbing is active (enabled by default; opt-out via KVHAWK_SCRUB_SECRETS=0)."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("KVHAWK_SCRUB_SECRETS", "1").strip().lower()
    return raw not in _ENV_FALSE


def _compile_patterns() -> tuple[tuple[str, str, re.Pattern[str]], ...]:
    pk_begin = "-----BEGIN " + r"[A-Z0-9 ]*PRIVATE KEY-----"
    pk_end = r"(?:[\s\S]*?-----END " + r"[A-Z0-9 ]*PRIVATE KEY-----|[^\r\n]*)"
    pre_b = r"(?<![A-Za-z0-9_])"
    post_b = r"(?![A-Za-z0-9_])"
    specs = [
        ("PRIVATE_KEY", "[REDACTED:PRIVATE_KEY]", re.compile(pk_begin + pk_end)),
        ("AWS_KEY", "[REDACTED:AWS_KEY]", re.compile(pre_b + r"(?:AK" + r"IA|AS" + r"IA)[0-9A-Z]{16}" + post_b)),
        (
            "GITHUB_TOKEN",
            "[REDACTED:GITHUB_TOKEN]",
            re.compile(
                pre_b
                + r"(?:"
                + "gh"
                + r"[pous]_[A-Za-z0-9]{16,}|"
                + "github"
                + r"_pat_[A-Za-z0-9_]{16,})"
                + post_b
            ),
        ),
        (
            "API_KEY",
            "[REDACTED:API_KEY]",
            re.compile(
                pre_b
                + r"(?:"
                + "sk"
                + r"_live_[A-Za-z0-9]{12,}|"
                + "rk"
                + r"_live_[A-Za-z0-9]{12,}|"
                + "sk"
                + r"-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}|"
                + "xox"
                + r"[baprs]-[0-9A-Za-z-]{10,}|"
                + "AI"
                + r"za[0-9A-Za-z_-]{20,}|"
                + "gl"
                + r"pat-[A-Za-z0-9_-]{14,}|"
                + "hf"
                + r"_[A-Za-z0-9]{18,})"
                + post_b
            ),
        ),
        (
            "JWT",
            "[REDACTED:JWT]",
            re.compile(pre_b + r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}" + post_b),
        ),
    ]
    return tuple(specs)


_TOKEN_PATTERNS = _compile_patterns()

_ENV_ASSIGN_RE = re.compile(
    r"(?im)^([ \t]*(?:export[ \t]+)?(?:[A-Za-z0-9_]*_)?(?:PASSWORD|PASSWD|API_KEY|SECRET_KEY|ACCESS_KEY|AUTH_TOKEN|SECRET|TOKEN)[ \t]*([:=])[ \t]*)"
    r"(?:"
    r'(")([^\r\n"]+)(")([ \t]*(?:#[^\r\n]*)?\r*)'
    r"|(')([^\r\n']+)(')([ \t]*(?:#[^\r\n]*)?\r*)"
    r"|()([^\r\n\t \"'#][^\r\n\"'#]*)()((?:#[^\r\n]*)?\r*)"
    r")$"
)

_PY_TYPE_PREFIX_RE = re.compile(
    r"^(?:int|str|float|bool|bytes|Any|object|list|dict|tuple|set|Optional|Union|"
    r"Sequence|Mapping|Iterable|Callable|Literal|Final|ClassVar|None|"
    r"string|number|boolean|unknown|never|void|undefined|any|Record|Array|Promise|Readonly|"
    r"String|usize|isize|u8|u16|u32|u64|u128|i8|i16|i32|i64|i128|f32|f64|Vec|Option|Result|Box|Arc|Rc)\b"
)
_PURE_NUM_RE = re.compile(r"^[+-]?[0-9][0-9_.]*,?$")
_DOTTED_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+")
_BARE_IDENT_RE = re.compile(r"(?:[a-z]+(?:_[a-z]+)+|_[a-z_]+|[a-z]+(?:[A-Z][a-z]+)+)")
_CONST_IDENT_RE = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+")
_CODE_EXPR_OP_RE = re.compile(r"\s+(?:or|and|if|else|for|in|not|[+\-*/%&|^])\s+")


def _line_number_at(text: str, offset: int) -> int:
    return text.count("\n", 0, max(0, offset)) + 1


def _is_placeholder_value(val: str, *, sep: str = "=", quoted: bool = False) -> bool:
    s = val.strip()
    if len(s) < 4:
        return True
    if not quoted:
        s_nocomma = s.rstrip(",;").strip()
        if sep == ":" and (
            "=" in s
            or _PY_TYPE_PREFIX_RE.match(s_nocomma)
            or re.fullmatch(r"[A-Z][A-Za-z_]*", s_nocomma)
            or s_nocomma.startswith(("&str", "&'"))
        ):
            return True
        if _PURE_NUM_RE.match(s):
            return True
        if _DOTTED_IDENT_RE.fullmatch(s_nocomma):
            return True
        if _BARE_IDENT_RE.fullmatch(s_nocomma) or _CONST_IDENT_RE.fullmatch(s_nocomma):
            return True
        if _CODE_EXPR_OP_RE.search(s_nocomma):
            return True
    low = s.rstrip(",").strip().lower()
    if low in _PLACEHOLDER_EXACT or low.startswith(("your_", "your-", "example_", "dummy_", "[redacted")):
        return True
    if s.startswith(("<", "${", "$")) and (s.endswith((">", "}")) or "$" in s):
        return True
    if any(ch in s for ch in ("(", ")", "[", "]", "{", "}")):
        return True
    if set(low) <= {"x", "*", "_", "-", "."}:
        return True
    return False


def scrub_secrets(
    text: str,
    *,
    enabled: bool | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Detect and redact high-confidence secrets, returning `(scrubbed_text, findings)`.

    Each finding dict contains only `{"kind", "line", "redacted_label"}` and never exposes the raw secret.
    """
    if not text or not scrub_secrets_enabled(enabled):
        return text, []

    out = str(text)
    findings: list[dict[str, Any]] = []

    for kind, label, pat in _TOKEN_PATTERNS:
        matches = list(pat.finditer(out))
        if not matches:
            continue
        for m in matches:
            findings.append({
                "kind": kind,
                "line": _line_number_at(out, m.start()),
                "redacted_label": label,
            })
        out = pat.sub(label, out)

    def _replace_env(m: re.Match[str]) -> str:
        prefix, sep = m.group(1), m.group(2)
        if m.group(3) is not None:
            quote, raw_val, close_q, suffix = m.group(3), m.group(4), m.group(5), m.group(6)
        elif m.group(7) is not None:
            quote, raw_val, close_q, suffix = m.group(7), m.group(8), m.group(9), m.group(10)
        else:
            raw_unq = m.group(12)
            trimmed = raw_unq.rstrip(" \t")
            quote, raw_val, close_q, suffix = "", trimmed, "", raw_unq[len(trimmed):] + m.group(14)
        val_clean = raw_val.strip()
        if _is_placeholder_value(val_clean, sep=sep, quoted=bool(quote)):
            return m.group(0)
        label = "[REDACTED:ENV_SECRET]"
        findings.append({
            "kind": "ENV_SECRET",
            "line": _line_number_at(out, m.start()),
            "redacted_label": label,
        })
        return f"{prefix}{quote}{label}{close_q}{suffix}"

    out = _ENV_ASSIGN_RE.sub(_replace_env, out)
    findings.sort(key=lambda f: (int(f["line"]), str(f["kind"])))
    return out, findings


def scrub_secrets_in_obj(
    obj: Any,
    *,
    enabled: bool | None = None,
) -> tuple[Any, list[dict[str, Any]]]:
    """Recursively scrub secrets inside nested strings/lists/dicts."""
    if not scrub_secrets_enabled(enabled):
        return obj, []
    if isinstance(obj, str):
        return scrub_secrets(obj, enabled=True)
    if isinstance(obj, list):
        out_l: list[Any] = []
        all_f: list[dict[str, Any]] = []
        for item in obj:
            c_item, f_item = scrub_secrets_in_obj(item, enabled=True)
            out_l.append(c_item)
            all_f.extend(f_item)
        return out_l, all_f
    if isinstance(obj, dict):
        out_d: dict[Any, Any] = {}
        all_f = []
        for k, v in obj.items():
            c_v, f_v = scrub_secrets_in_obj(v, enabled=True)
            out_d[k] = c_v
            all_f.extend(f_v)
        return out_d, all_f
    return obj, []
