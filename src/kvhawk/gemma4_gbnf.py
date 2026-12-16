"""Native Gemma-4 `<|tool_call>` Schema-to-GBNF Compiler, Parser & Argument Healer.

Zero-PyTorch CPU default: pure Python standard library only.

Compiles OpenAI / JSON-Schema function declarations into linear-size `llama.cpp`
GBNF grammars (`.gbnf`) matching Gemma-4's canonical tool-calling format:
  - Optional `<|channel>thought\\n<channel|>` prefix
  - One or more `<|tool_call>call:FN_NAME{k1:v1,k2:v2}<tool_call|>` blocks
  - Alphabetical (`dictsort`) property order with O(m) comma-free rules
  - `<|"|>...<|"|>` string delimiters, strict enums, integers, numbers, booleans,
    arrays, and nested objects
  - Optional `<|tool_response>` / `<turn|>` stop markers and text abstention
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

GEMMA4_GBNF_SCHEMA = "kvhawk.gemma4_gbnf/v1"

STRING_DELIM = '<|"|>'
TOOL_CALL_START = "<|tool_call>"
TOOL_CALL_END = "<tool_call|>"
TOOL_RESPONSE_STOP = "<|tool_response>"
TURN_END = "<turn|>"
THOUGHT_EMPTY = "<|channel>thought\n<channel|>"


def _sanitize_rule_name(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9-]+", "-", name.replace("_", "-")).strip("-").lower()
    return s or "rule"


def _gbnf_escape_literal(text: str) -> str:
    out: list[str] = ['"']
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def compile_gemma4_tools_to_gbnf(
    tools: list[dict[str, Any]],
    allow_parallel: bool = True,
    allow_text_abstention: bool = True,
    allow_thought_prefix: bool = True,
) -> str:
    """Compile OpenAI-format `tools` schemas into a strict `llama.cpp` GBNF grammar for Gemma-4."""
    if not tools:
        raise ValueError("tools list must be non-empty to compile a Gemma-4 tool GBNF grammar.")

    rules: list[tuple[str, str]] = []
    used_names: set[str] = set()

    def _alloc_rule(base: str) -> str:
        cand = _sanitize_rule_name(base)
        if cand not in used_names:
            used_names.add(cand)
            return cand
        idx = 2
        while f"{cand}-{idx}" in used_names:
            idx += 1
        final = f"{cand}-{idx}"
        used_names.add(final)
        return final

    def _compile_schema_value(schema: dict[str, Any], name_hint: str, is_required: bool = False) -> str:
        if "enum" in schema and schema["enum"]:
            rname = _alloc_rule(f"{name_hint}-enum")
            alts: list[str] = []
            for ev in schema["enum"]:
                if isinstance(ev, str):
                    alts.append(_gbnf_escape_literal(f"{STRING_DELIM}{ev}{STRING_DELIM}"))
                elif isinstance(ev, bool):
                    alts.append('"true"' if ev else '"false"')
                elif ev is None:
                    alts.append('"null"')
                else:
                    alts.append(_gbnf_escape_literal(str(ev)))
            rules.append((rname, " | ".join(alts)))
            return rname

        stype = schema.get("type", "string")
        if isinstance(stype, list):
            non_null = [t for t in stype if t != "null"]
            nullable = "null" in stype
            base_t = non_null[0] if non_null else "string"
        else:
            base_t = str(stype).lower()
            nullable = bool(schema.get("nullable", False))

        if base_t == "string":
            min_len = schema.get("minLength")
            if min_len is not None:
                n_min = max(0, int(min_len))
                if n_min == 0:
                    core = "g4-string"
                elif n_min == 1:
                    core = "g4-nonempty-string"
                elif n_min <= 64:
                    rname = _alloc_rule(f"{name_hint}-minlen{n_min}")
                    rep = " ".join(["g4-str-char"] * n_min)
                    rules.append((rname, f'"<|\\"|>" {rep} g4-str-char* "<|\\"|>"'))
                    core = rname
                else:
                    core = "g4-nonempty-string"
            else:
                require_nonempty = is_required and not nullable
                core = "g4-nonempty-string" if require_nonempty else "g4-string"
        elif base_t == "integer":
            core = "g4-int"
        elif base_t == "number":
            core = "g4-number"
        elif base_t == "boolean":
            core = "g4-bool"
        elif base_t == "array":
            items_schema = schema.get("items") or {"type": "string"}
            item_rule = _compile_schema_value(items_schema, f"{name_hint}-item")
            rname = _alloc_rule(f"{name_hint}-arr")
            min_items = int(schema.get("minItems") or 0)
            if min_items >= 1:
                extra_min = "".join(f' "," {item_rule}' for _ in range(min_items - 1))
                rules.append((rname, f'"[" {item_rule}{extra_min} ( "," {item_rule} )* "]"'))
            else:
                rules.append((rname, f'"[" ( {item_rule} ( "," {item_rule} )* )? "]"'))
            core = rname
        elif base_t == "object":
            core = _compile_object(schema, name_hint)
        else:
            core = "g4-any"

        if nullable:
            nname = _alloc_rule(f"{name_hint}-nullable")
            rules.append((nname, f'{core} | "null"'))
            return nname
        return core

    def _compile_object(obj_schema: dict[str, Any], name_hint: str) -> str:
        props: dict[str, dict[str, Any]] = obj_schema.get("properties") or {}
        req_set = set(obj_schema.get("required") or [])
        rname = _alloc_rule(f"{name_hint}-obj")
        if not props:
            rules.append((rname, '"{" "}"'))
            return rname

        sorted_keys = sorted(props.keys())
        kv_rules: list[str] = []
        req_indices: list[int] = []
        for idx, k in enumerate(sorted_keys):
            val_rule = _compile_schema_value(props[k], f"{name_hint}-{k}", is_required=(k in req_set))
            kv_r = _alloc_rule(f"{name_hint}-kv-{k}")
            rules.append((kv_r, f'{_gbnf_escape_literal(k + ":")} {val_rule}'))
            kv_rules.append(kv_r)
            if k in req_set:
                req_indices.append(idx)

        if req_indices:
            first_req = req_indices[0]
            req_idx_set = set(req_indices)
            parts: list[str] = []
            for i in range(first_req):
                parts.append(f'( {kv_rules[i]} "," )?')
            parts.append(kv_rules[first_req])
            for i in range(first_req + 1, len(sorted_keys)):
                if i in req_idx_set:
                    parts.append(f'"," {kv_rules[i]}')
                else:
                    parts.append(f'( "," {kv_rules[i]} )?')
            body_expr = " ".join(parts)
            rules.append((rname, f'"\\{{" {body_expr} "\\}}"'.replace("\\{", "{").replace("\\}", "}")))
        else:
            branches: list[str] = ['""']
            for i in range(len(sorted_keys)):
                tail = [kv_rules[i]] + [f'( "," {kv_rules[j]} )?' for j in range(i + 1, len(sorted_keys))]
                branches.append(" ".join(tail))
            body_r = _alloc_rule(f"{name_hint}-optbody")
            rules.append((body_r, " | ".join(branches)))
            rules.append((rname, f'"\\{{" {body_r} "\\}}"'.replace("\\{", "{").replace("\\}", "}")))
        return rname

    call_rules: list[str] = []
    for t in tools:
        fn = t["function"] if "function" in t else t
        fn_name = fn["name"]
        params_schema = fn.get("parameters") or {"type": "object", "properties": {}}
        obj_rule = _compile_object(params_schema, f"fn-{fn_name}")
        c_rule = _alloc_rule(f"call-{fn_name}")
        prefix_lit = _gbnf_escape_literal(f"{TOOL_CALL_START}call:{fn_name}")
        end_lit = _gbnf_escape_literal(TOOL_CALL_END)
        rules.append((c_rule, f"{prefix_lit} {obj_rule} {end_lit}"))
        call_rules.append(c_rule)

    thought_expr = f'( {_gbnf_escape_literal(THOUGHT_EMPTY)} )? ' if allow_thought_prefix else ""
    any_call_expr = " | ".join(call_rules)
    repeat_calls = " ( any-tool-call )*" if allow_parallel else ""

    header_rules: list[tuple[str, str]] = []
    if allow_text_abstention:
        header_rules.append(("root", f"{thought_expr}( tool-turn | abstention-turn )"))
        header_rules.append(("tool-turn", f"any-tool-call{repeat_calls} ( tool-stop )?"))
        header_rules.append(("abstention-turn", '[^<\\x00-\\x08] [^<]* ( "<turn|>" )?'))
    else:
        header_rules.append(("root", f"{thought_expr}tool-turn"))
        header_rules.append(("tool-turn", f"any-tool-call{repeat_calls} ( tool-stop )?"))

    header_rules.append(("any-tool-call", any_call_expr))
    header_rules.append(("tool-stop", f'{_gbnf_escape_literal(TOOL_RESPONSE_STOP)} | {_gbnf_escape_literal(TURN_END)}'))

    prim_rules: list[tuple[str, str]] = [
        ("g4-string", '"<|\\"|>" g4-str-char* "<|\\"|>"'),
        ("g4-nonempty-string", '"<|\\"|>" g4-str-char+ "<|\\"|>"'),
        ("g4-str-char", '[^<\\x00-\\x08] | "<" [^|]'),
        ("g4-int", '"-"? ( "0" | [1-9] [0-9]* )'),
        ("g4-number", 'g4-int ( "." [0-9]+ )? ( [eE] [-+]? [0-9]+ )?'),
        ("g4-bool", '"true" | "false"'),
        ("g4-any", 'g4-string | g4-number | g4-bool | "null"'),
    ]

    lines = [
        "# Auto-generated Native Gemma-4 Tool-Calling GBNF Grammar (kvhawk.gemma4_gbnf)",
        f"# Tools ({len(tools)}): " + ", ".join((t.get("function", t))["name"] for t in tools),
        "",
    ]
    for r_lhs, r_rhs in header_rules + rules + prim_rules:
        lines.append(f"{r_lhs} ::= {r_rhs}")
    return "\n".join(lines) + "\n"


class _IncompletePrefix(Exception):
    """Raised when `text` ends cleanly at the end of input and is a valid prefix."""


class Gemma4ToolPrefixAcceptor:
    """Exact recursive-descent prefix & full-string validator for Gemma-4 tool schemas."""

    def __init__(
        self,
        tools: list[dict[str, Any]],
        allow_parallel: bool = True,
        allow_text_abstention: bool = True,
        allow_thought_prefix: bool = True,
    ):
        self.allow_parallel = allow_parallel
        self.allow_text_abstention = allow_text_abstention
        self.allow_thought_prefix = allow_thought_prefix
        self.fn_schemas: dict[str, dict[str, Any]] = {}
        for t in tools:
            fn = t["function"] if "function" in t else t
            self.fn_schemas[fn["name"]] = fn.get("parameters") or {"type": "object", "properties": {}}
        self.fn_names = sorted(self.fn_schemas.keys())

    @staticmethod
    def _match_lit(s: str, pos: int, lit: str) -> int | None:
        rem = s[pos:]
        if len(rem) < len(lit):
            if lit.startswith(rem):
                raise _IncompletePrefix()
            return None
        if rem.startswith(lit):
            return pos + len(lit)
        return None

    def _parse_string(self, s: str, pos: int, nonempty: bool = False, min_length: int | None = None) -> int | None:
        p = self._match_lit(s, pos, STRING_DELIM)
        if p is None:
            return None
        close_idx = s.find(STRING_DELIM, p)
        if close_idx == -1:
            raise _IncompletePrefix()
        req_len = max(int(min_length), 1 if nonempty else 0) if min_length is not None else (1 if nonempty else 0)
        if (close_idx - p) < req_len:
            return None
        return close_idx + len(STRING_DELIM)

    def _parse_int(self, s: str, pos: int, allow_float: bool = False) -> int | None:
        n = len(s)
        if pos >= n:
            raise _IncompletePrefix()
        p = pos
        if s[p] == "-":
            p += 1
            if p >= n:
                raise _IncompletePrefix()
        if not s[p].isdigit():
            return None
        if s[p] == "0":
            p += 1
            if p < n and s[p].isdigit():
                return None
        else:
            while p < n and s[p].isdigit():
                p += 1
        if allow_float and p < n and s[p] == ".":
            p += 1
            if p >= n:
                raise _IncompletePrefix()
            if not s[p].isdigit():
                return None
            while p < n and s[p].isdigit():
                p += 1
        if allow_float and p < n and s[p] in ("e", "E"):
            p += 1
            if p >= n:
                raise _IncompletePrefix()
            if s[p] in ("+", "-"):
                p += 1
                if p >= n:
                    raise _IncompletePrefix()
            if not s[p].isdigit():
                return None
            while p < n and s[p].isdigit():
                p += 1
        return p

    def _parse_value(self, s: str, pos: int, schema: dict[str, Any], is_required: bool = False) -> int | None:
        if pos >= len(s):
            raise _IncompletePrefix()

        if "enum" in schema and schema["enum"]:
            lits = [
                (
                    f"{STRING_DELIM}{ev}{STRING_DELIM}"
                    if isinstance(ev, str)
                    else ("true" if ev is True else ("false" if ev is False else ("null" if ev is None else str(ev))))
                )
                for ev in schema["enum"]
            ]
            lits.sort(key=len, reverse=True)
            any_incomplete = False
            for lit in lits:
                try:
                    p = self._match_lit(s, pos, lit)
                    if p is not None:
                        return p
                except _IncompletePrefix:
                    any_incomplete = True
            if any_incomplete:
                raise _IncompletePrefix()
            return None

        stype = schema.get("type", "string")
        if isinstance(stype, list):
            non_null = [t for t in stype if t != "null"]
            nullable = "null" in stype
            base_t = non_null[0] if non_null else "string"
        else:
            base_t = str(stype).lower()
            nullable = bool(schema.get("nullable", False))

        if nullable:
            try:
                pn = self._match_lit(s, pos, "null")
                if pn is not None:
                    return pn
            except _IncompletePrefix:
                raise

        if base_t == "string":
            min_len = schema.get("minLength")
            nonempty = (int(min_len) >= 1) if min_len is not None else (is_required and not nullable)
            return self._parse_string(s, pos, nonempty=nonempty, min_length=(int(min_len) if min_len is not None else None))
        if base_t == "integer":
            return self._parse_int(s, pos, allow_float=False)
        if base_t == "number":
            return self._parse_int(s, pos, allow_float=True)
        if base_t == "boolean":
            any_inc = False
            for b_lit in ("true", "false"):
                try:
                    pb = self._match_lit(s, pos, b_lit)
                    if pb is not None:
                        return pb
                except _IncompletePrefix:
                    any_inc = True
            if any_inc:
                raise _IncompletePrefix()
            return None
        if base_t == "array":
            p = self._match_lit(s, pos, "[")
            if p is None:
                return None
            if p >= len(s):
                raise _IncompletePrefix()
            min_items = int(schema.get("minItems") or 0)
            if s[p] == "]":
                return (p + 1) if min_items <= 0 else None
            item_s = schema.get("items") or {"type": "string"}
            count = 0
            while True:
                p = self._parse_value(s, p, item_s)
                if p is None:
                    return None
                count += 1
                if p >= len(s):
                    raise _IncompletePrefix()
                if s[p] == "]":
                    return (p + 1) if count >= min_items else None
                if s[p] != ",":
                    return None
                p += 1
                if p >= len(s):
                    raise _IncompletePrefix()
        if base_t == "object":
            return self._parse_object(s, pos, schema)
        return None

    def _parse_object(self, s: str, pos: int, obj_schema: dict[str, Any]) -> int | None:
        p = self._match_lit(s, pos, "{")
        if p is None:
            return None
        props: dict[str, dict[str, Any]] = obj_schema.get("properties") or {}
        req_set = set(obj_schema.get("required") or [])
        sorted_keys = sorted(props.keys())

        if p >= len(s):
            raise _IncompletePrefix()
        if s[p] == "}":
            return (p + 1) if not req_set else None

        last_key_idx = -1
        seen_keys: set[str] = set()
        while True:
            matched_next_p: int | None = None
            any_incomplete = False
            for cand_idx in range(last_key_idx + 1, len(sorted_keys)):
                k = sorted_keys[cand_idx]
                skipped_req = any(sorted_keys[mid] in req_set for mid in range(last_key_idx + 1, cand_idx))
                if skipped_req:
                    break
                try:
                    pk = self._match_lit(s, p, f"{k}:")
                except _IncompletePrefix:
                    any_incomplete = True
                    continue
                if pk is not None:
                    pv = self._parse_value(s, pk, props[k], is_required=(k in req_set))
                    if pv is not None:
                        matched_next_p = pv
                        last_key_idx = cand_idx
                        seen_keys.add(k)
                    break

            if matched_next_p is None:
                if any_incomplete:
                    raise _IncompletePrefix()
                return None

            p = matched_next_p
            if p >= len(s):
                raise _IncompletePrefix()
            if s[p] == "}":
                if req_set.issubset(seen_keys):
                    return p + 1
                return None
            if s[p] == ",":
                if last_key_idx + 1 >= len(sorted_keys):
                    return None
                p += 1
                if p >= len(s):
                    raise _IncompletePrefix()
                continue
            return None

    def _parse_single_call(self, s: str, pos: int) -> int | None:
        p = self._match_lit(s, pos, f"{TOOL_CALL_START}call:")
        if p is None:
            return None
        any_inc = False
        for fn_name in self.fn_names:
            try:
                pf = self._match_lit(s, p, fn_name)
            except _IncompletePrefix:
                any_inc = True
                continue
            if pf is not None:
                po = self._parse_object(s, pf, self.fn_schemas[fn_name])
                if po is None:
                    continue
                pe = self._match_lit(s, po, TOOL_CALL_END)
                return pe
        if any_inc:
            raise _IncompletePrefix()
        return None

    def _check(self, s: str, require_complete: bool) -> bool:
        if not s:
            return not require_complete
        try:
            pos = 0
            if self.allow_thought_prefix and s.startswith("<|channel>"):
                p_th = self._match_lit(s, 0, THOUGHT_EMPTY)
                if p_th is None:
                    return False
                pos = p_th
                if pos >= len(s):
                    return not require_complete

            if s[pos:].startswith("<"):
                if self.allow_thought_prefix and pos == 0 and THOUGHT_EMPTY.startswith(s):
                    return not require_complete
                p = self._parse_single_call(s, pos)
                if p is None:
                    return False
                while self.allow_parallel and p < len(s):
                    rem_p = s[p:]
                    if len(rem_p) < len(TOOL_CALL_START) and TOOL_CALL_START.startswith(rem_p):
                        raise _IncompletePrefix()
                    if rem_p.startswith(TOOL_CALL_START):
                        p2 = self._parse_single_call(s, p)
                        if p2 is None:
                            return False
                        p = p2
                    else:
                        break
                if p >= len(s):
                    return not require_complete
                any_stop_inc = False
                for stop_lit in (TOOL_RESPONSE_STOP, TURN_END):
                    try:
                        ps = self._match_lit(s, p, stop_lit)
                        if ps is not None and ps == len(s):
                            return True
                    except _IncompletePrefix:
                        any_stop_inc = True
                if any_stop_inc:
                    return not require_complete
                return False

            if not self.allow_text_abstention:
                return False
            if TOOL_CALL_START in s[pos:] or TOOL_RESPONSE_STOP in s[pos:]:
                return False
            end_idx = s.find(TURN_END, pos)
            if end_idx != -1:
                return (end_idx + len(TURN_END)) == len(s)
            rem = s[pos:]
            if "<|tool" in rem:
                return False
            return not require_complete
        except _IncompletePrefix:
            return not require_complete

    def accepts_prefix(self, text: str) -> bool:
        return self._check(text, require_complete=False)

    def accepts_complete(self, text: str) -> bool:
        return self._check(text, require_complete=True)


_PLACEHOLDER_TOKENS = {
    "unknown",
    "tbd",
    "todo",
    "n/a",
    "na",
    "null",
    "undefined",
    "unspecified",
    "missing",
    "placeholder",
    "not_provided",
    "not provided",
    "not_specified",
    "not specified",
    "fill_me_in",
    "?",
    "???",
}
_SENTINEL_IDENT_RE = re.compile(r"^(required|missing|placeholder|unknown|dummy)_[a-z0-9_]+$", re.IGNORECASE)
_UPPER_TEMPLATE_IDENT_RE = re.compile(r"^(YOUR|INSERT|ENTER|FILL)_[A-Z0-9_]+$")
_SQUARE_PLACEHOLDER_RE = re.compile(
    r"^\[\s*(enter|insert|provide|specify|your|missing|unknown|placeholder|tbd|todo|required)\b[^\]]*\]$",
    re.IGNORECASE,
)
_ANGLE_PLACEHOLDER_RE = re.compile(r"^<[a-zA-Z_][a-zA-Z0-9_ .:-]{0,63}>$")
_CURLY_PLACEHOLDER_RE = re.compile(r"^(\{\{[^{}]{1,64}\}\}|\{[a-zA-Z_][a-zA-Z0-9_ -]{0,48}\})$")


def is_placeholder_value(val: Any, enum_values: list[Any] | None = None) -> bool:
    """Return True if `val` is an empty/placeholder string synthesized by a quantized model."""
    if not isinstance(val, str):
        return False
    s = val.strip()
    if not s:
        return True
    if enum_values:
        low_s = s.lower()
        for ev in enum_values:
            if str(ev).strip().lower() == low_s:
                return False
    if s.lower() in _PLACEHOLDER_TOKENS:
        return True
    if _SENTINEL_IDENT_RE.match(s) or _UPPER_TEMPLATE_IDENT_RE.match(s):
        return True
    if _SQUARE_PLACEHOLDER_RE.match(s) or _ANGLE_PLACEHOLDER_RE.match(s) or _CURLY_PLACEHOLDER_RE.match(s):
        return True
    return False


_IBAN_RE = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}$")


def _fails_schema_pattern_or_format(prop_name: str, value: str, sub: dict[str, Any]) -> bool:
    trimmed = value.strip()
    min_len = sub.get("minLength")
    if min_len is not None and len(value) < int(min_len):
        return True
    max_len = sub.get("maxLength")
    if max_len is not None and len(value) > int(max_len):
        return True
    pattern = sub.get("pattern")
    if isinstance(pattern, str) and pattern:
        try:
            if not re.search(pattern, trimmed):
                return True
        except re.error:
            pass
    low_name = prop_name.lower()
    fmt = str(sub.get("format", "")).lower()
    if fmt == "iban" or low_name == "iban" or low_name.endswith("_iban"):
        compact = re.sub(r"\s+", "", trimmed).upper()
        if not _IBAN_RE.match(compact):
            return True
    return False


def _matches_json_type(val: Any, schema: dict[str, Any]) -> bool:
    stype = schema.get("type")
    if stype is None:
        return True
    if isinstance(stype, list):
        non_null = [t for t in stype if t != "null"]
        nullable = "null" in stype
        base_t = non_null[0] if non_null else "string"
    else:
        base_t = str(stype).lower()
        nullable = bool(schema.get("nullable", False))
    if val is None:
        return nullable
    if base_t == "string":
        return isinstance(val, str)
    if base_t == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if base_t == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))
    if base_t == "boolean":
        return isinstance(val, bool)
    if base_t == "array":
        return isinstance(val, list)
    if base_t == "object":
        return isinstance(val, dict)
    return True


def _validate_value_against_schema(
    prop_name: str,
    v: Any,
    sub: dict[str, Any],
    *,
    is_required: bool,
) -> str | None:
    if v is None:
        stype = sub.get("type")
        nullable = bool(sub.get("nullable", False)) or (isinstance(stype, list) and "null" in stype)
        return None if nullable else prop_name
    if not _matches_json_type(v, sub):
        return prop_name
    enum_vals = sub.get("enum")
    if enum_vals:
        matched_enum = any(type(v) is type(ev) and v == ev for ev in enum_vals) or (
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and any(isinstance(ev, (int, float)) and not isinstance(ev, bool) and v == ev for ev in enum_vals)
        )
        if not matched_enum:
            return prop_name
    if isinstance(v, str):
        if is_required and is_placeholder_value(v, enum_vals):
            return prop_name
        if not is_required and v.strip() != "" and is_placeholder_value(v, enum_vals):
            return prop_name
        if _fails_schema_pattern_or_format(prop_name, v, sub):
            return prop_name
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        mn = sub.get("minimum")
        if mn is not None and v < mn:
            return prop_name
        mx = sub.get("maximum")
        if mx is not None and v > mx:
            return prop_name
        emn = sub.get("exclusiveMinimum")
        if emn is not None and v <= emn:
            return prop_name
        emx = sub.get("exclusiveMaximum")
        if emx is not None and v >= emx:
            return prop_name
    elif isinstance(v, list):
        min_items = sub.get("minItems")
        if min_items is not None:
            if len(v) < int(min_items):
                return prop_name
        elif is_required and len(v) == 0:
            return prop_name
        max_items = sub.get("maxItems")
        if max_items is not None and len(v) > int(max_items):
            return prop_name
        item_schema = sub.get("items") if isinstance(sub.get("items"), dict) else None
        if item_schema is not None:
            item_enum = item_schema.get("enum")
            if is_required and len(v) == 1 and is_placeholder_value(v[0], item_enum):
                return prop_name
            for idx, item in enumerate(v):
                bad_item = _validate_value_against_schema(
                    f"{prop_name}[{idx}]",
                    item,
                    item_schema,
                    is_required=is_required,
                )
                if bad_item is not None:
                    return bad_item
        elif is_required and len(v) == 1 and is_placeholder_value(v[0], None):
            return prop_name
    elif isinstance(v, dict):
        if is_required and not v and (sub.get("required") or []):
            return prop_name
        nested = find_missing_or_placeholder_required(v, sub)
        if nested is not None:
            return f"{prop_name}.{nested}"
    return None


def find_missing_or_placeholder_required(args: Any, params_schema: dict[str, Any]) -> str | None:
    """Return the first missing, type-mismatched, placeholder, unknown, or format-invalid field, or None."""
    if not isinstance(args, dict):
        return "<root>"
    props = params_schema.get("properties") or {}
    req = params_schema.get("required") or []

    if params_schema.get("additionalProperties") is False:
        for k in args:
            if k not in props:
                return k

    for name in req:
        if name not in args:
            return name
        sub = props.get(name) or {}
        bad = _validate_value_against_schema(name, args.get(name), sub, is_required=True)
        if bad is not None:
            return bad

    req_set = set(req)
    for name, v in args.items():
        if name in req_set or name not in props or v is None:
            continue
        sub = props[name] or {}
        bad = _validate_value_against_schema(name, v, sub, is_required=False)
        if bad is not None:
            return bad
    return None


_UNQUOTED_KEY_RE = re.compile(r'([\{,]\s*)([A-Za-z_][A-Za-z0-9_-]*)\s*:')


def _gemma4_args_to_json(raw_obj: str, *, require_gemma4_strings: bool = False) -> dict[str, Any]:
    """Convert native Gemma-4 `{k:<|"|>v<|"|>,n:1}` text into a Python dict."""
    s = raw_obj.strip()
    if not s.startswith("{") or not s.endswith("}"):
        raise ValueError("Gemma-4 arguments must be enclosed in {...}")
    out: list[str] = []
    i = 0
    n = len(s)
    chunk_start = 0
    while i < n:
        if s.startswith(STRING_DELIM, i):
            if i > chunk_start:
                seg = s[chunk_start:i]
                if require_gemma4_strings and '"' in seg:
                    raise ValueError('Bare JSON quote outside <|"|> delimiter in strict Gemma-4 mode')
                out.append(_UNQUOTED_KEY_RE.sub(r'\1"\2":', seg))
            i += len(STRING_DELIM)
            end = s.find(STRING_DELIM, i)
            if end == -1:
                raise ValueError("Unterminated Gemma-4 string delimiter")
            out.append(json.dumps(s[i:end]))
            i = end + len(STRING_DELIM)
            chunk_start = i
        else:
            i += 1
    if chunk_start < n:
        seg = s[chunk_start:n]
        if require_gemma4_strings and '"' in seg:
            raise ValueError('Bare JSON quote outside <|"|> delimiter in strict Gemma-4 mode')
        out.append(_UNQUOTED_KEY_RE.sub(r'\1"\2":', seg))
    converted = "".join(out)
    parsed = json.loads(converted)
    if not isinstance(parsed, dict):
        raise ValueError("Parsed Gemma-4 arguments are not an object")
    return parsed


def parse_gemma4_tool_calls(text: str, *, strict: bool = False) -> list[dict[str, Any]]:
    """Extract and parse all `<|tool_call>call:FN{...}<tool_call|>` blocks from model output.

    When `strict=True`, rejects unclosed blocks, stray text, or extra trailing garbage.
    """
    calls: list[dict[str, Any]] = []
    pattern = re.compile(r"<\|tool_call>call:([A-Za-z0-9_.-]+)(\{.*?\})<tool_call\|>", re.DOTALL)
    if not strict:
        for m in pattern.finditer(text):
            fn_name = m.group(1)
            args = _gemma4_args_to_json(m.group(2))
            calls.append({"name": fn_name, "arguments": args})
        return calls

    s = text
    pos = 0
    if s.startswith(THOUGHT_EMPTY):
        pos = len(THOUGHT_EMPTY)
    while pos < len(s) and s[pos].isspace():
        pos += 1
    while pos < len(s):
        if s.startswith(TOOL_RESPONSE_STOP, pos):
            pos += len(TOOL_RESPONSE_STOP)
            break
        if s.startswith(TURN_END, pos):
            pos += len(TURN_END)
            break
        m = pattern.match(s, pos)
        if not m:
            raise ValueError(f"Unexpected trailing or malformed tool-call content at offset {pos}")
        calls.append({"name": m.group(1), "arguments": _gemma4_args_to_json(m.group(2), require_gemma4_strings=True)})
        pos = m.end()
        while pos < len(s) and s[pos].isspace():
            pos += 1
    if pos < len(s):
        rem = s[pos:].strip()
        if rem not in ("", TOOL_RESPONSE_STOP, TURN_END):
            raise ValueError(f"Trailing garbage after tool call stop marker: {rem!r}")
    if not calls:
        raise ValueError("No valid Gemma-4 tool call blocks found")
    return calls


def validate_tool_call_arguments(
    fn_name: str,
    arguments: dict[str, Any] | str,
    tools: list[dict[str, Any]],
) -> tuple[bool, str | None]:
    """Post-parse strict schema validator for OpenAI or Gemma-4 tool calls."""
    fn_map: dict[str, dict[str, Any]] = {}
    for t in tools:
        fn = t["function"] if "function" in t else t
        fn_map[fn["name"]] = fn.get("parameters") or {"type": "object", "properties": {}}
    if fn_name not in fn_map:
        return False, f"unknown_function:{fn_name}"
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except Exception:
            try:
                parsed = _gemma4_args_to_json(arguments)
            except Exception as exc:
                return False, f"invalid_arguments_json:{exc}"
    else:
        parsed = arguments
    bad_field = find_missing_or_placeholder_required(parsed, fn_map[fn_name])
    if bad_field is not None:
        return False, f"invalid_or_missing_field:{bad_field}"
    return True, None


def _levenshtein_bounded(a: str, b: str, max_dist: int = 2) -> int:
    if a == b:
        return 0
    if max_dist < 0:
        max_dist = 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            cur[j] = v
            if v < row_min:
                row_min = v
        if row_min > max_dist:
            return max_dist + 1
        prev = cur
    return prev[lb]


def _snap_closest_candidate(
    value: str,
    candidates: list[str],
    max_edit_distance: int,
) -> str | None:
    """Return unique closest match within `max_edit_distance`, or None if ambiguous/none."""
    if not candidates or max_edit_distance <= 0:
        return None
    # Exact case-insensitive match first
    low = value.lower()
    ci_matches = [c for c in candidates if c.lower() == low]
    if len(ci_matches) == 1:
        return ci_matches[0]

    best_dist = max_edit_distance + 1
    best_cands: list[str] = []
    for cand in candidates:
        d = _levenshtein_bounded(value, cand, max_edit_distance)
        if d <= max_edit_distance:
            if d < best_dist:
                best_dist = d
                best_cands = [cand]
            elif d == best_dist:
                best_cands.append(cand)
    if len(best_cands) == 1:
        return best_cands[0]
    return None


def heal_and_validate_tool_calls(
    calls: list[dict[str, Any]] | str,
    tools: list[dict[str, Any]],
    max_edit_distance: int = 2,
    *,
    messages: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Repair minor quantized-model key/enum typos within `max_edit_distance` and reject placeholders.

    Args:
        calls: Parsed list of tool-call dicts (`{"name", "arguments"}` or OpenAI `{"function": ...}`)
               or raw Gemma-4 output string.
        tools: List of OpenAI/JSON-Schema tool definitions.
        max_edit_distance: Maximum Levenshtein distance for key and enum typo repair (default: 2).
        messages: Optional conversation messages for prompt-grounded literal snapping.

    Returns:
        `(healed_calls, error_message_or_none)`
    """
    fn_map: dict[str, dict[str, Any]] = {}
    for t in tools:
        fn = t["function"] if "function" in t else t
        fn_map[fn["name"]] = fn.get("parameters") or {"type": "object", "properties": {}}

    if isinstance(calls, str):
        raw_str = calls.strip()
        parsed_calls: list[dict[str, Any]] = []
        if raw_str.startswith("[") or raw_str.startswith("{"):
            try:
                loaded = json.loads(raw_str)
                parsed_calls = loaded if isinstance(loaded, list) else [loaded]
            except Exception:
                parsed_calls = []
        if not parsed_calls:
            try:
                parsed_calls = parse_gemma4_tool_calls(calls)
            except Exception as exc:
                return [], f"Failed to parse Gemma-4 tool calls: {exc}"
        if not parsed_calls:
            return [], "No valid Gemma-4 tool call blocks found."
        calls_list = parsed_calls
    else:
        calls_list = list(calls)

    if not calls_list:
        return [], "No tool calls provided."

    full_user = ""
    bt_spans: list[str] = []
    bt_tokens: list[str] = []
    prompt_nums: list[float] = []
    if messages:
        user_texts = [str(m.get("content", "")) for m in messages if m.get("role") == "user"]
        full_user = "\n".join(user_texts)
        bt_spans = [m.group(1).strip() for m in re.finditer(r"`([^`\n]{4,160})`", full_user)]
        for sp in bt_spans:
            for tok in sp.split():
                if len(tok) >= 6 and tok not in bt_tokens:
                    bt_tokens.append(tok)
        for nm in re.finditer(r"(?<![A-Za-z0-9_.-])(\d+(?:\.\d+)?)(?![A-Za-z0-9_.-])", full_user):
            try:
                prompt_nums.append(float(nm.group(1)))
            except ValueError:
                pass

    def _heal_str(s: str, enum_vals: list[Any] | None) -> str:
        if enum_vals:
            if any(isinstance(ev, str) and s == ev for ev in enum_vals):
                return s
            if is_placeholder_value(s, enum_vals):
                return s
            str_enums = [ev for ev in enum_vals if isinstance(ev, str)]
            snapped = _snap_closest_candidate(s, str_enums, max_edit_distance)
            if snapped is not None:
                return snapped
        if not full_user:
            return s
        if s in full_user:
            return s
        if len(s) >= 6 and max_edit_distance > 0:
            cands = [
                (sp, _levenshtein_bounded(s, sp, max_edit_distance))
                for sp in bt_spans
                if 1 <= _levenshtein_bounded(s, sp, max_edit_distance) <= max_edit_distance
                and (_levenshtein_bounded(s, sp, max_edit_distance) / max(len(s), len(sp))) <= 0.15
            ]
            uniq = list({sp: d for sp, d in cands}.items())
            if len(uniq) == 1:
                return uniq[0][0]
        if " " in s and bt_tokens and max_edit_distance > 0:
            parts = s.split(" ")
            changed = False
            for idx, pt in enumerate(parts):
                if len(pt) >= 8 and pt not in full_user:
                    tcands = [
                        (bt, _levenshtein_bounded(pt, bt, max_edit_distance))
                        for bt in bt_tokens
                        if 1 <= _levenshtein_bounded(pt, bt, max_edit_distance) <= max_edit_distance
                        and (_levenshtein_bounded(pt, bt, max_edit_distance) / max(len(pt), len(bt))) <= 0.15
                    ]
                    tuniq = list({bt: d for bt, d in tcands}.items())
                    if len(tuniq) == 1:
                        parts[idx] = tuniq[0][0]
                        changed = True
            if changed:
                return " ".join(parts)
        return s

    def _heal_num(v: int | float, sub_schema: dict[str, Any]) -> int | float:
        if not prompt_nums:
            return v
        fv = float(v)
        if fv <= 0 or any(math.isclose(fv, pn, rel_tol=1e-5, abs_tol=1e-5) for pn in prompt_nums):
            return v
        for mult in (10.0, 0.1):
            cand = fv * mult
            matches = [pn for pn in prompt_nums if math.isclose(cand, pn, rel_tol=1e-5, abs_tol=1e-5)]
            if matches:
                target = matches[0]
                if str(sub_schema.get("type", "")).lower() == "integer" and float(target).is_integer():
                    return int(round(target))
                return int(round(target)) if isinstance(v, int) and float(target).is_integer() else float(target)
        return v

    def _heal_obj(obj: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
        props = schema.get("properties") or {}
        out = dict(obj)
        nested_props = {
            nk: nv
            for nk, nv in props.items()
            if isinstance(nv, dict) and str(nv.get("type", "")).lower() == "object" and isinstance(nv.get("properties"), dict)
        }
        # 1. Relocate flattened child properties back into declared nested object
        for k in list(out.keys()):
            if k not in props:
                for nk, nschema in nested_props.items():
                    if k in (nschema.get("properties") or {}):
                        if isinstance(out.get(nk), dict):
                            if k not in out[nk]:
                                out[nk] = dict(out[nk])
                                out[nk][k] = out[k]
                            del out[k]
                            break
        # 2. Repair minor parameter key typos within `max_edit_distance`
        if props and max_edit_distance > 0:
            for k in list(out.keys()):
                if k in props:
                    continue
                avail_keys = [pk for pk in props.keys() if pk not in out]
                snapped_k = _snap_closest_candidate(k, avail_keys, max_edit_distance)
                if snapped_k is not None:
                    out[snapped_k] = out.pop(k)
        # 3. Recursively heal string/enum values, numbers, lists, and nested objects
        for k, val in list(out.items()):
            sub = props.get(k) or {}
            if isinstance(val, str):
                out[k] = _heal_str(val, sub.get("enum"))
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                out[k] = _heal_num(val, sub)
            elif isinstance(val, list):
                item_sub = sub.get("items") if isinstance(sub.get("items"), dict) else {}
                out[k] = [
                    _heal_str(x, item_sub.get("enum"))
                    if isinstance(x, str)
                    else (
                        _heal_num(x, item_sub)
                        if isinstance(x, (int, float)) and not isinstance(x, bool)
                        else (_heal_obj(x, item_sub) if isinstance(x, dict) else x)
                    )
                    for x in val
                ]
            elif isinstance(val, dict):
                out[k] = _heal_obj(val, sub)
        return out

    healed_calls: list[dict[str, Any]] = []
    for tc in calls_list:
        if "function" in tc and isinstance(tc["function"], dict):
            fn_name = tc["function"]["name"]
            raw_args = tc["function"].get("arguments", {})
        else:
            fn_name = tc.get("name", "")
            raw_args = tc.get("arguments", {})

        if fn_name not in fn_map:
            return [], f"Unknown tool `{fn_name}`."

        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
            except Exception:
                try:
                    parsed_args = _gemma4_args_to_json(raw_args)
                except Exception as exc:
                    return [], f"Invalid arguments for `{fn_name}`: {exc}"
        else:
            parsed_args = json.loads(json.dumps(raw_args))

        if not isinstance(parsed_args, dict):
            return [], f"Arguments for `{fn_name}` must be a JSON object."

        schema = fn_map[fn_name]
        healed_args = _heal_obj(parsed_args, schema)
        ok, err = validate_tool_call_arguments(fn_name, healed_args, tools)
        if not ok:
            bad_field = (err or "parameter").split(":", 1)[-1]
            return [], f"Invalid or missing parameter `{bad_field}` for `{fn_name}`."
        healed_calls.append({"name": fn_name, "arguments": healed_args})

    return healed_calls, None


__all__ = [
    "GEMMA4_GBNF_SCHEMA",
    "STRING_DELIM",
    "TOOL_CALL_START",
    "TOOL_CALL_END",
    "TOOL_RESPONSE_STOP",
    "TURN_END",
    "THOUGHT_EMPTY",
    "Gemma4ToolPrefixAcceptor",
    "compile_gemma4_tools_to_gbnf",
    "parse_gemma4_tool_calls",
    "is_placeholder_value",
    "find_missing_or_placeholder_required",
    "validate_tool_call_arguments",
    "heal_and_validate_tool_calls",
]
