"""Contexture: Deterministic tool-supersession pruning for multi-turn agent histories (zero deps, zero PyTorch, zero LLM)."""
from __future__ import annotations

import copy
import json
import os
import posixpath
import re
import shlex
from typing import Any, Mapping, Sequence

_ENV_FALSE = frozenset({"0", "false", "no", "off", "disabled"})

_DETAIL_RANK: dict[str, int] = {
    "skeleton": 1,
    "focused": 2,
    "full": 3,
}

_READ_TOOL_NAMES = frozenset({
    "read_file",
    "view_file",
    "read",
    "cat",
    "open_file",
    "get_file",
    "file_read",
    "fs_read",
    "kvhawk_read",
    "kvhawk_read_many",
})

_EDIT_TOOL_NAMES = frozenset({
    "edit_file",
    "write_file",
    "create_file",
    "patch_file",
    "apply_patch",
    "replace_file_content",
    "multi_replace_file_content",
    "kvhawk_edit_symbol",
})

_SHELL_TOOL_NAMES = frozenset({
    "run_command",
    "bash",
    "shell",
    "exec",
    "execute_command",
    "terminal",
    "run_shell",
})

_FILE_HEADER_RE = re.compile(
    r"^\s*(?:\[FILE:\s*([^\]]+?)\]|/\*\s*===\s*FILE:\s*([^=\n]+?)\s*===\s*\*/|File:\s*([^\s\r\n]+))",
    re.MULTILINE,
)

_CMD_PROMPT_RE = re.compile(r"^\s*(?:\$\s+)?([^\r\n]+)")
_ENV_ASSIGN_PREFIX_RE = re.compile(r"^(?:[A-Za-z_][A-Za-z0-9_]*=(?:\"[^\"]*\"|'[^']*'|\S+)\s+)+")

_REDIR_TOKENS = frozenset({"|", "||", ">", ">>", "<", "<<", "2>", "2>>", "&>", "1>", "2>&1"})

_PYTEST_NOISE_FLAGS = frozenset({
    "-q", "--quiet", "-v", "--verbose", "-vv", "-vvv", "-s", "-x", "--exitfirst",
    "-l", "--showlocals", "--ff", "--failed-first", "--nf", "--new-first",
    "--lf", "--last-failed", "--sw", "--stepwise", "-ra", "-rA", "-rs", "-rx", "-rf",
    "--collect-only", "--co", "--no-header", "--no-summary", "--no-cov",
    "--strict-markers", "--strict-config", "--tb", "--color", "--durations", "--verbosity",
})
_PYTEST_VALUE_NOISE_FLAGS = frozenset({"--tb", "--color", "--durations", "--verbosity"})
_PYTEST_VALUE_TARGET_FLAGS = frozenset({"-k", "-m", "-c", "--ignore", "--ignore-glob", "--deselect", "--rootdir"})

_GIT_DIFF_NOISE_FLAGS = frozenset({
    "--no-color", "--color", "--no-ext-diff", "--ext-diff", "--no-prefix",
    "-p", "--patch", "--stat", "--numstat", "--shortstat", "--summary",
    "--name-only", "--name-status", "-w", "--ignore-all-space",
    "-b", "--ignore-space-change", "--minimal", "--patience", "--histogram",
    "--unified",
})
_GIT_DIFF_VALUE_NOISE_FLAGS = frozenset({"-U", "--unified"})

_GIT_STATUS_NOISE_FLAGS = frozenset({
    "-s", "--short", "-b", "--branch", "--porcelain", "-v", "--verbose",
    "-u", "--untracked-files", "--ignored", "--no-renames",
})

_CARGO_NOISE_FLAGS = frozenset({
    "-q", "--quiet", "-v", "--verbose", "-vv", "--color", "--message-format",
    "--nocapture", "--show-output", "--no-fail-fast",
})
_CARGO_VALUE_NOISE_FLAGS = frozenset({"--color", "--message-format"})
_CARGO_VALUE_TARGET_FLAGS = frozenset({"-p", "--package", "--bin", "--test", "--example", "--features", "--target"})

_GO_TEST_NOISE_FLAGS = frozenset({"-v", "-json"})
_GO_TEST_VALUE_TARGET_FLAGS = frozenset({"-run", "-bench", "-tags"})

_RUFF_NOISE_FLAGS = frozenset({"-q", "--quiet", "-v", "--verbose", "--no-cache", "--output-format", "--show-fixes", "--statistics"})
_RUFF_VALUE_NOISE_FLAGS = frozenset({"--output-format"})

_MYPY_NOISE_FLAGS = frozenset({
    "-v", "--verbose", "-q", "--quiet", "--pretty", "--no-pretty",
    "--no-error-summary", "--show-error-codes", "--show-column-numbers",
    "--color-output", "--no-color-output",
})
_MYPY_VALUE_TARGET_FLAGS = frozenset({"-p", "--package", "-m", "--module", "--config-file"})

_TSC_NOISE_FLAGS = frozenset({"--noEmit", "--noemit", "--pretty", "--listFiles", "--listfiles"})
_TSC_VALUE_TARGET_FLAGS = frozenset({"-p", "--project"})

_JS_TEST_NOISE_FLAGS = frozenset({"-s", "--silent", "--verbose", "--run", "--no-color", "--reporter"})
_JS_TEST_VALUE_NOISE_FLAGS = frozenset({"--reporter"})
_JS_TEST_VALUE_TARGET_FLAGS = frozenset({"-t", "--testNamePattern"})


def prune_superseded_enabled(explicit: bool | None = None) -> bool:
    """Return True if deterministic tool-supersession pruning is active (opt-out via KVHAWK_PRUNE_SUPERSEDED=0)."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("KVHAWK_PRUNE_SUPERSEDED", "1").strip().lower()
    return raw not in _ENV_FALSE


def _est_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _norm_path(raw: str) -> str:
    s = str(raw or "").strip().strip("\"'").replace("\\", "/").rstrip(":")
    if not s:
        return ""
    s = re.sub(r"/{2,}", "/", s)
    norm = posixpath.normpath(s)
    if norm == "." and s not in (".", "./"):
        return ""
    return norm


def _norm_detail(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    return s if s in _DETAIL_RANK else "full"


def _to_int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _extract_span_bounds(mapping: Mapping[str, Any]) -> tuple[int | None, int | None]:
    s_line: int | None = None
    e_line: int | None = None
    for sk in ("start_line", "line_start", "StartLine", "startLine", "from_line"):
        v = _to_int_or_none(mapping.get(sk))
        if v is not None:
            s_line = v
            break
    for ek in ("end_line", "line_end", "EndLine", "endLine", "to_line"):
        v = _to_int_or_none(mapping.get(ek))
        if v is not None:
            e_line = v
            break
    if s_line is None and e_line is None:
        vr = mapping.get("view_range")
        if isinstance(vr, (list, tuple)) and len(vr) >= 2:
            s_line = _to_int_or_none(vr[0])
            e_line = _to_int_or_none(vr[1])
    if s_line is None and e_line is None:
        off = _to_int_or_none(mapping.get("offset"))
        lim = _to_int_or_none(mapping.get("limit"))
        if off is not None and lim is not None:
            s_line = off
            e_line = off + max(0, lim - 1)
        elif off is not None:
            s_line = off
        elif lim is not None:
            s_line = 1
            e_line = lim
    return (s_line, e_line)


def _parse_args_obj(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return {}


def _extract_read_specs_from_args(args: Mapping[str, Any]) -> list[tuple[str, int | None, int | None, str]]:
    """Extract normalized `(rel_path, start_line, end_line, detail)` tuples from read tool arguments."""
    specs: list[tuple[str, int | None, int | None, str]] = []
    top_detail = _norm_detail(args.get("detail"))
    top_s, top_e = _extract_span_bounds(args)

    def _add(spec: tuple[str, int | None, int | None, str]) -> None:
        if spec[0] and spec not in specs:
            specs.append(spec)

    for k in ("rel_path", "path", "file_path", "target_file", "TargetFile", "Path", "filename", "file"):
        v = args.get(k)
        if isinstance(v, str) and v.strip():
            _add((_norm_path(v), top_s, top_e, top_detail))

    for list_k in ("spans", "paths", "files"):
        lv = args.get(list_k)
        if isinstance(lv, list):
            for item in lv:
                if isinstance(item, str) and item.strip():
                    _add((_norm_path(item), top_s, top_e, top_detail))
                elif isinstance(item, Mapping):
                    for pk in ("rel_path", "path", "file_path", "target_file", "file"):
                        pv = item.get(pk)
                        if isinstance(pv, str) and pv.strip():
                            sp_s, sp_e = _extract_span_bounds(item)
                            if sp_s is None and sp_e is None:
                                sp_s, sp_e = top_s, top_e
                            sp_det = _norm_detail(item.get("detail") if item.get("detail") is not None else top_detail)
                            _add((_norm_path(pv), sp_s, sp_e, sp_det))
                            break
    return specs


def _split_shell_tokens(part: str) -> list[str]:
    try:
        return shlex.split(part)
    except ValueError:
        return part.split()


def _strip_redirections(tokens: list[str]) -> tuple[list[str], bool, bool]:
    """Return `(cmd_tokens_before_redir, has_pipe, has_redir)`."""
    out: list[str] = []
    has_pipe = False
    has_redir = False
    for tok in tokens:
        if tok in _REDIR_TOKENS or tok.startswith(("|", ">", "<")):
            if "|" in tok:
                has_pipe = True
            if ">" in tok or "<" in tok:
                has_redir = True
            break
        out.append(tok)
    return out, has_pipe, has_redir


def _extract_target_tokens(
    tokens: list[str],
    *,
    noise_flags: frozenset[str],
    value_noise_flags: frozenset[str] = frozenset(),
    value_target_flags: frozenset[str] = frozenset(),
    canonical_flags: Mapping[str, str] | None = None,
    preserve_dot_ellipsis: bool = False,
    skip_short_r_report: bool = False,
) -> list[str]:
    targets: list[str] = []
    after_dashdash = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        i += 1
        if not after_dashdash and tok == "--":
            after_dashdash = True
            continue
        if not after_dashdash and tok.startswith("-"):
            if canonical_flags and tok in canonical_flags:
                targets.append(canonical_flags[tok])
                continue
            if skip_short_r_report and re.match(r"^-r[A-Za-z]+$", tok):
                continue
            if tok in value_noise_flags:
                if i < len(tokens):
                    i += 1
                continue
            if tok in value_target_flags:
                if i < len(tokens):
                    val = tokens[i]
                    i += 1
                    targets.append(f"{tok}={_norm_path(val)}")
                else:
                    targets.append(tok)
                continue
            flag_head = tok.split("=", 1)[0]
            if tok in noise_flags or flag_head in noise_flags:
                continue
            if tok.startswith("-U") and len(tok) > 2 and tok[2:].isdigit():
                continue
            if "=" in tok and flag_head in value_target_flags:
                lhs, rhs = tok.split("=", 1)
                targets.append(f"{lhs}={_norm_path(rhs)}")
                continue
            targets.append(tok)
            continue
        if preserve_dot_ellipsis and tok == "./...":
            targets.append("./...")
        else:
            np = _norm_path(tok)
            if np:
                targets.append(np)
    return targets


def _split_shell_segments(cmd: str) -> list[tuple[str, str]]:
    """Split shell command on `&&`, `||`, `;` outside single/double quotes, returning `(segment, op_before)`."""
    segments: list[tuple[str, str]] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    op_before = ""
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue
        if not in_single and not in_double:
            two = cmd[i : i + 2]
            if two in ("&&", "||"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append((seg, op_before))
                buf.clear()
                op_before = two
                i += 2
                continue
            if ch == ";":
                seg = "".join(buf).strip()
                if seg:
                    segments.append((seg, op_before))
                buf.clear()
                op_before = ";"
                i += 1
                continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        segments.append((tail, op_before))
    return segments


def _consume_git_subcommand(tokens: list[str]) -> tuple[str, list[str], list[str]]:
    """Strip git global options before subcommand and return `(subcmd_lower, remaining_tokens, scope_tokens)`."""
    scope_tokens: list[str] = []
    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if not tok.startswith("-"):
            return tok.lower(), tokens[i + 1 :], scope_tokens
        if tok == "-C":
            if i + 1 < len(tokens):
                scope_tokens.append(f"-C={_norm_path(tokens[i + 1])}")
                i += 2
            else:
                i += 1
        elif tok.startswith("-C") and len(tok) > 2:
            scope_tokens.append(f"-C={_norm_path(tok[2:])}")
            i += 1
        elif tok in ("--git-dir", "--work-tree"):
            if i + 1 < len(tokens):
                scope_tokens.append(f"{tok}={_norm_path(tokens[i + 1])}")
                i += 2
            else:
                i += 1
        elif tok.startswith(("--git-dir=", "--work-tree=")):
            lhs, rhs = tok.split("=", 1)
            scope_tokens.append(f"{lhs}={_norm_path(rhs)}")
            i += 1
        elif tok == "-c":
            i += 2
        else:
            i += 1
    return "", [], scope_tokens


def _resolve_cwd_join(active_cwd: str | None, raw_dir: str) -> str | None:
    nd = _norm_path(raw_dir)
    if not nd or nd == "-":
        return None
    if nd.startswith(("/", "~")):
        return nd
    if active_cwd:
        return posixpath.normpath(posixpath.join(active_cwd, nd))
    return nd


def _with_cwd_key(base_key: str, active_cwd: str | None) -> str:
    if not active_cwd:
        return base_key
    return f"{base_key}::cwd={active_cwd}"


def _analyze_shell_command(cmd: str) -> tuple[list[tuple[str, Any]], bool]:
    """Classify shell commands into `(events, is_chained_and)` preserving target and directory scope."""
    s = str(cmd or "").strip()
    if not s:
        return [], False
    events: list[tuple[str, Any]] = []
    active_cwd: str | None = None
    seen_non_cd_segment = False
    is_chained_and = False

    for seg, op_before in _split_shell_segments(s):
        part = _ENV_ASSIGN_PREFIX_RE.sub("", seg.strip()).strip()
        if not part:
            continue
        raw_tokens = _split_shell_tokens(part)
        if not raw_tokens:
            continue
        tokens, has_pipe, has_redir = _strip_redirections(raw_tokens)
        if not tokens:
            continue
        head = tokens[0].lower()
        head_base = head.rsplit("/", 1)[-1]

        if head_base == "cd":
            if len(tokens) == 1:
                active_cwd = "~"
            else:
                active_cwd = _resolve_cwd_join(active_cwd, tokens[1])
            continue

        if op_before == "&&" and seen_non_cd_segment:
            is_chained_and = True
        seen_non_cd_segment = True

        if head_base == "cat":
            if has_pipe or has_redir:
                continue
            after_dashdash = False
            for tok in tokens[1:]:
                if not after_dashdash and tok == "--":
                    after_dashdash = True
                    continue
                if not after_dashdash and tok.startswith("-"):
                    continue
                np = _norm_path(tok)
                if np:
                    if active_cwd and not np.startswith(("/", "~")):
                        np = posixpath.normpath(posixpath.join(active_cwd, np))
                    ev = ("file_read", (np, None, None, "full"))
                    if ev not in events:
                        events.append(ev)
            continue

        if head_base == "git":
            subcmd, rest, scope_tokens = _consume_git_subcommand(tokens)
            if subcmd == "diff":
                targets = scope_tokens + _extract_target_tokens(
                    rest,
                    noise_flags=_GIT_DIFF_NOISE_FLAGS,
                    value_noise_flags=_GIT_DIFF_VALUE_NOISE_FLAGS,
                    canonical_flags={"--cached": "--staged", "--staged": "--staged"},
                )
                key = f"git_diff::{' '.join(targets)}" if targets else "git_diff"
                events.append(("git_diff", _with_cwd_key(key, active_cwd)))
                continue
            if subcmd == "status":
                targets = scope_tokens + _extract_target_tokens(rest, noise_flags=_GIT_STATUS_NOISE_FLAGS)
                key = f"git_status::{' '.join(targets)}" if targets else "git_status"
                events.append(("git_status", _with_cwd_key(key, active_cwd)))
                continue

        # Detect python -m <tool>, uv/poetry run <tool>, npx <tool>, or direct <tool>
        tool_name = ""
        tool_rest: list[str] = []
        if head_base == "pytest":
            tool_name = "pytest"
            tool_rest = tokens[1:]
        elif re.match(r"^python[0-9.]*$", head_base) and len(tokens) >= 3 and tokens[1] == "-m":
            mod = tokens[2].lower()
            if mod in ("pytest", "ruff", "mypy"):
                tool_name = mod
                tool_rest = tokens[3:]
        elif head_base in ("uv", "poetry") and len(tokens) >= 3 and tokens[1].lower() == "run":
            sub = tokens[2].lower().rsplit("/", 1)[-1]
            if sub in ("pytest", "ruff", "mypy"):
                tool_name = sub
                tool_rest = tokens[3:]
        elif head_base == "npx" and len(tokens) >= 2:
            sub = tokens[1].lower().rsplit("/", 1)[-1]
            if sub in ("vitest", "jest", "tsc"):
                tool_name = sub
                tool_rest = tokens[2:]
        elif head_base in ("ruff", "mypy", "tsc", "vitest", "jest"):
            tool_name = head_base
            tool_rest = tokens[1:]
        elif head_base == "cargo" and len(tokens) >= 2 and tokens[1].lower() in ("test", "check", "clippy", "build"):
            tool_name = f"cargo {tokens[1].lower()}"
            tool_rest = tokens[2:]
        elif head_base == "go" and len(tokens) >= 2 and tokens[1].lower() == "test":
            tool_name = "go test"
            tool_rest = tokens[2:]
        elif head_base in ("npm", "pnpm", "yarn", "bun") and (
            (len(tokens) >= 2 and tokens[1].lower() == "test")
            or (len(tokens) >= 3 and tokens[1].lower() == "run" and tokens[2].lower() == "test")
        ):
            tool_name = "npm test"
            tool_rest = tokens[3:] if (len(tokens) >= 3 and tokens[1].lower() == "run") else tokens[2:]

        if tool_name == "pytest":
            targets = _extract_target_tokens(
                tool_rest,
                noise_flags=_PYTEST_NOISE_FLAGS,
                value_noise_flags=_PYTEST_VALUE_NOISE_FLAGS,
                value_target_flags=_PYTEST_VALUE_TARGET_FLAGS,
                skip_short_r_report=True,
            )
            key = f"pytest::{' '.join(targets)}" if targets else "pytest"
            events.append(("test_run", _with_cwd_key(key, active_cwd)))
        elif tool_name.startswith("cargo "):
            targets = _extract_target_tokens(
                tool_rest,
                noise_flags=_CARGO_NOISE_FLAGS,
                value_noise_flags=_CARGO_VALUE_NOISE_FLAGS,
                value_target_flags=_CARGO_VALUE_TARGET_FLAGS,
            )
            key = f"{tool_name}::{' '.join(targets)}" if targets else tool_name
            events.append(("test_run", _with_cwd_key(key, active_cwd)))
        elif tool_name == "go test":
            targets = _extract_target_tokens(
                tool_rest,
                noise_flags=_GO_TEST_NOISE_FLAGS,
                value_target_flags=_GO_TEST_VALUE_TARGET_FLAGS,
                preserve_dot_ellipsis=True,
            )
            key = f"go test::{' '.join(targets)}" if targets else "go test"
            events.append(("test_run", _with_cwd_key(key, active_cwd)))
        elif tool_name == "ruff":
            if tool_rest and tool_rest[0].lower() == "check":
                tool_rest = tool_rest[1:]
            targets = _extract_target_tokens(
                tool_rest,
                noise_flags=_RUFF_NOISE_FLAGS,
                value_noise_flags=_RUFF_VALUE_NOISE_FLAGS,
            )
            key = f"ruff::{' '.join(targets)}" if targets else "ruff"
            events.append(("test_run", _with_cwd_key(key, active_cwd)))
        elif tool_name == "mypy":
            targets = _extract_target_tokens(
                tool_rest,
                noise_flags=_MYPY_NOISE_FLAGS,
                value_target_flags=_MYPY_VALUE_TARGET_FLAGS,
            )
            key = f"mypy::{' '.join(targets)}" if targets else "mypy"
            events.append(("test_run", _with_cwd_key(key, active_cwd)))
        elif tool_name == "tsc":
            targets = _extract_target_tokens(
                tool_rest,
                noise_flags=_TSC_NOISE_FLAGS,
                value_target_flags=_TSC_VALUE_TARGET_FLAGS,
            )
            key = f"tsc::{' '.join(targets)}" if targets else "tsc"
            events.append(("test_run", _with_cwd_key(key, active_cwd)))
        elif tool_name in ("npm test", "vitest", "jest"):
            targets = _extract_target_tokens(
                tool_rest,
                noise_flags=_JS_TEST_NOISE_FLAGS,
                value_noise_flags=_JS_TEST_VALUE_NOISE_FLAGS,
                value_target_flags=_JS_TEST_VALUE_TARGET_FLAGS,
            )
            key = f"{tool_name}::{' '.join(targets)}" if targets else tool_name
            events.append(("test_run", _with_cwd_key(key, active_cwd)))
    return events, is_chained_and


def _classify_shell_command_events(cmd: str) -> list[tuple[str, Any]]:
    """Classify shell commands into canonical `(kind, payload)` events preserving target scope."""
    events, _ = _analyze_shell_command(cmd)
    return events


def _classify_shell_command(cmd: str) -> tuple[str, str] | None:
    evs = _classify_shell_command_events(cmd)
    if not evs:
        return None
    kind, payload = evs[0]
    if kind == "file_read" and isinstance(payload, tuple):
        return (kind, str(payload[0]))
    return (kind, str(payload))


_JSON_ERR_PREFIX_RE = re.compile(r'^\{\s*"(?:ok"\s*:\s*false\b|error"\s*:)', re.IGNORECASE)
_CHAINED_FAIL_RE = re.compile(
    r"(?:^|\n)(?:"
    r"FAILED\b|"
    r"ERRORS?\b|"
    r"={3,}\s*\d+\s+(?:failed|error)|"
    r"test result:\s*FAILED|"
    r"---\s*FAIL:|"
    r"FAIL\s+|"
    r"Found\s+\d+\s+errors?\b|"
    r"error\s+TS\d{4}:|"
    r"error\[E\d+\]:|"
    r"fatal:|"
    r"Traceback \(most recent call last\):|"
    r"(?:FileNotFoundError|PermissionError|IsADirectoryError|NotADirectoryError|OSError|IOError|Error)\s*:|"
    r"[^\n]*\bcommand not found\b|"
    r"[^\n]*\bNo such file or directory\b|"
    r"[^\n]*\bexit(?:ed)?(?:\s+with)?\s+code\s+[1-9]\d*"
    r")",
    re.IGNORECASE,
)


def _is_error_tool_result(
    text: str,
    *,
    is_error_flag: bool = False,
    kind: str = "",
    is_chained: bool = False,
) -> bool:
    """Return True if a tool result is errored, failed, empty, or short-circuited before sub-commands ran."""
    if is_error_flag:
        return True
    s = str(text or "")
    stripped = s.strip()
    if not stripped:
        return True

    lines = stripped.splitlines()
    if lines and lines[0].lstrip().startswith("$ "):
        body = "\n".join(lines[1:]).strip()
        if not body:
            return True
    else:
        body = stripped

    body_lines = body.splitlines()
    head_lines = body_lines[:3]
    head_joined = "\n".join(head_lines)

    if is_chained or kind == "chained":
        if _JSON_ERR_PREFIX_RE.match(body):
            return True
        if _CHAINED_FAIL_RE.search(body):
            return True
        if body.startswith("{") and len(body) <= 4096:
            try:
                obj = json.loads(body)
                if isinstance(obj, dict) and (obj.get("ok") is False or bool(obj.get("error"))):
                    return True
            except Exception:
                pass
        return False

    # Genuine test-runner output on a single target CAN supersede an earlier run of the same target,
    # unless it failed to invoke the runner (empty, is_error=True, command not found, or top-level crash).
    if kind == "test_run":
        if re.search(r"\bcommand not found\b", head_joined, re.IGNORECASE):
            return True
        if _JSON_ERR_PREFIX_RE.match(body):
            return True
        if body.startswith((
            "FileNotFoundError",
            "PermissionError",
            "IsADirectoryError",
            "NotADirectoryError",
            "OSError:",
            "IOError:",
            "Error:",
            "error:",
            "Traceback (most recent call last):",
            "fatal:",
        )):
            return True
        return False

    # file_read / git_diff / git_status / unknown single-tool outputs
    if _JSON_ERR_PREFIX_RE.match(body):
        return True
    if body.startswith("{") and len(body) <= 4096:
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and (obj.get("ok") is False or bool(obj.get("error"))):
                return True
        except Exception:
            pass

    err_prefixes = (
        "FileNotFoundError",
        "PermissionError",
        "IsADirectoryError",
        "NotADirectoryError",
        "OSError:",
        "IOError:",
        "Error:",
        "error:",
        "[ERROR]",
        "Traceback (most recent call last):",
        "fatal:",
    )
    if any(ln.lstrip().startswith(err_prefixes) for ln in head_lines):
        return True
    if re.search(r"\bcommand not found\b", head_joined, re.IGNORECASE):
        return True
    if not body.startswith(("[FILE:", "/* === FILE:", "diff --git ")):
        if any(
            re.search(r"(?:No such file or directory|Permission denied|Is a directory)", ln, re.IGNORECASE)
            for ln in head_lines
        ):
            return True
    return False


def _replace_content_text_preserving_nontext(content: Any, placeholder: str) -> Any:
    """Replace text block(s) in list content with one placeholder block while preserving non-text blocks."""
    if not isinstance(content, list):
        return placeholder
    has_non_text = any(
        not (
            isinstance(blk, str)
            or (isinstance(blk, Mapping) and str(blk.get("type") or "").lower() == "text")
        )
        for blk in content
    )
    if not has_non_text:
        return placeholder
    new_blocks: list[Any] = []
    inserted = False
    for blk in content:
        is_txt_blk = isinstance(blk, str) or (
            isinstance(blk, Mapping) and str(blk.get("type") or "").lower() == "text"
        )
        if is_txt_blk:
            if not inserted:
                new_blocks.append({"type": "text", "text": placeholder})
                inserted = True
        else:
            new_blocks.append(blk)
    if not inserted:
        new_blocks.insert(0, {"type": "text", "text": placeholder})
    return new_blocks


def _classify_text_signature(
    text: str,
    *,
    default_detail: str = "full",
) -> list[tuple[str, Any]]:
    """Detect canonical tool-output signatures directly from structured tool output text."""
    s = str(text or "")
    if not s or s.lstrip().startswith("[SUPERSEDED:"):
        return []

    m_hdr = _FILE_HEADER_RE.match(s)
    if m_hdr:
        raw_p = next((g for g in m_hdr.groups() if g), "")
        np = _norm_path(raw_p)
        if np:
            return [("file_read", (np, None, None, default_detail))]

    # kvhawk_read_many JSON payload
    stripped = s.lstrip()
    if stripped.startswith("{") and '"spans"' in stripped[:600]:
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and isinstance(obj.get("spans"), list):
                top_detail = _norm_detail(obj.get("detail") if obj.get("detail") is not None else default_detail)
                specs: list[tuple[str, tuple[str, int | None, int | None, str]]] = []
                seen_specs: set[tuple[str, int | None, int | None, str]] = set()
                for sp in obj["spans"]:
                    if isinstance(sp, dict) and isinstance(sp.get("rel_path"), str):
                        np = _norm_path(sp["rel_path"])
                        if np:
                            s_ln, e_ln = _extract_span_bounds(sp)
                            sp_det = _norm_detail(sp.get("detail") if sp.get("detail") is not None else top_detail)
                            spec = (np, s_ln, e_ln, sp_det)
                            if spec not in seen_specs:
                                seen_specs.add(spec)
                                specs.append(("file_read", spec))
                if specs:
                    return specs
        except Exception:
            pass

    first_line = _CMD_PROMPT_RE.match(s)
    if first_line and (s.lstrip().startswith("$ ") or re.match(r"^\s*cat\s+", s)):
        cmd_evs = _classify_shell_command_events(first_line.group(1))
        if cmd_evs:
            return cmd_evs

    if stripped.startswith("diff --git ") or "\ndiff --git " in s[:512]:
        return [("git_diff", "git_diff")]

    if stripped.startswith("On branch ") and (
        "Changes not staged for commit:" in s[:600]
        or "Changes to be committed:" in s[:600]
        or "Untracked files:" in s[:600]
        or "nothing to commit" in s[:600]
    ):
        return [("git_status", "git_status")]

    if "=== test session starts ===" in s[:600] or re.search(r"={4,}\s+\d+\s+(?:passed|failed|error)", s):
        return [("test_run", "pytest")]
    if ("Running unittests" in s[:600] or "test result: ok." in s or "test result: FAILED." in s) and (
        "passed;" in s or "Running " in s[:400]
    ):
        return [("test_run", "cargo test")]
    if "=== RUN   " in s[:600] and ("--- PASS:" in s or "--- FAIL:" in s or "\nPASS\n" in s):
        return [("test_run", "go test")]
    if re.search(r"\berror TS\d{4}:", s[:1000]):
        return [("test_run", "tsc")]
    if "Success: no issues found" in s or re.search(r"Found \d+ errors? in \d+ files?", s):
        return [("test_run", "mypy")]
    if "All checks passed!" in s and ("ruff" in s[:200].lower() or len(s) >= 200):
        return [("test_run", "ruff")]

    return []


def _extract_block_text(block_content: Any) -> str:
    if isinstance(block_content, str):
        return block_content
    if isinstance(block_content, list):
        parts: list[str] = []
        for item in block_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "\n".join(parts)
    if block_content is None:
        return ""
    return str(block_content)


def _classify_tool_call(tool_name: str, args: Mapping[str, Any]) -> tuple[list[tuple[str, Any]], bool, bool]:
    """Return `(events, is_edit, is_chained)` for a tool call name + arguments.

    Edit/write/patch tools never emit `file_read` supersession markers so prior reads stay intact.
    """
    tname = str(tool_name or "").strip().lower()
    if tname in _EDIT_TOOL_NAMES:
        return ([], True, False)
    if tname in _READ_TOOL_NAMES:
        specs = _extract_read_specs_from_args(args)
        return ([("file_read", sp) for sp in specs], False, False)
    if tname in _SHELL_TOOL_NAMES or "command" in args or "CommandLine" in args or "cmd" in args:
        cmd = str(args.get("command") or args.get("CommandLine") or args.get("cmd") or args.get("script") or "")
        evs, is_chained = _analyze_shell_command(cmd)
        if evs:
            return (evs, False, is_chained)
    return ([], False, False)


def _read_covers(
    newer: tuple[str, int | None, int | None, str],
    older: tuple[str, int | None, int | None, str],
) -> bool:
    """Return True iff `newer` read `(path, start, end, detail)` fully covers `older`."""
    p2, s2, e2, d2 = newer
    p1, s1, e1, d1 = older
    if p2 != p1:
        return False
    if _DETAIL_RANK.get(d2, 3) < _DETAIL_RANK.get(d1, 3):
        return False
    if s2 is None and e2 is None:
        return True
    if s2 is not None and e2 is not None and s1 is not None and e1 is not None:
        return s2 <= s1 and e2 >= e1
    return False


def _event_display_key(kind: str, payload: Any) -> str:
    if kind == "file_read" and isinstance(payload, tuple):
        return str(payload[0])
    return str(payload)


def prune_superseded_tool_outputs(
    messages: Sequence[Mapping[str, Any]],
    *,
    min_chars_to_prune: int = 240,
) -> dict[str, Any]:
    """Deterministically replace superseded older tool outputs with compact 1-line placeholders.

    Supports OpenAI/Ollama (`tool_calls` + `role="tool"`) and Anthropic (`tool_use` + `tool_result`).
    Never prunes plain `role="user"` or `role="assistant"` prose messages.
    """
    pruned_msgs: list[Any] = [
        copy.deepcopy(dict(m)) if isinstance(m, Mapping) else copy.deepcopy(m)
        for m in messages
    ]
    if not pruned_msgs:
        return {
            "messages": pruned_msgs,
            "pruned_count": 0,
            "tokens_pruned": 0,
            "superseded_kinds": {},
        }

    min_chars = max(0, int(min_chars_to_prune))
    call_index: dict[str, list[tuple[str, Any]]] = {}
    call_chained_index: dict[str, bool] = {}
    call_detail_index: dict[str, str] = {}
    edit_call_ids: set[str] = set()

    # Entry tuple: (msg_idx, part_idx_or_none, kind, payload)
    # part_idx_or_none is int for Anthropic `tool_result` list item, None for `role="tool"` message
    events: list[tuple[int, int | None, str, Any]] = []

    def _index_tool_call(tc_id: str, tname: str, targs: Mapping[str, Any]) -> None:
        ev_list, is_edit, is_chained = _classify_tool_call(tname, targs)
        if not tc_id:
            return
        if is_edit:
            edit_call_ids.add(tc_id)
            return
        if ev_list:
            call_index[tc_id] = ev_list
            if is_chained:
                call_chained_index[tc_id] = True
        if str(tname or "").strip().lower() in _READ_TOOL_NAMES and targs.get("detail") is not None:
            call_detail_index[tc_id] = _norm_detail(targs.get("detail"))

    for idx, msg in enumerate(pruned_msgs):
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").strip().lower()

        if role == "assistant":
            tcalls = msg.get("tool_calls")
            if isinstance(tcalls, list):
                for tc in tcalls:
                    if not isinstance(tc, Mapping):
                        continue
                    tc_id = str(tc.get("id") or "")
                    fn = tc.get("function")
                    if isinstance(fn, Mapping):
                        tname = str(fn.get("name") or "")
                        targs = _parse_args_obj(fn.get("arguments"))
                    else:
                        tname = str(tc.get("name") or "")
                        targs = _parse_args_obj(tc.get("arguments") or tc.get("input"))
                    _index_tool_call(tc_id, tname, targs)

            content = msg.get("content")
            if isinstance(content, list):
                for item in content:
                    if not isinstance(item, Mapping):
                        continue
                    if str(item.get("type") or "").lower() == "tool_use":
                        tc_id = str(item.get("id") or "")
                        tname = str(item.get("name") or "")
                        targs = _parse_args_obj(item.get("input"))
                        _index_tool_call(tc_id, tname, targs)
            continue

        if role == "tool":
            tc_id = str(msg.get("tool_call_id") or "")
            tname = str(msg.get("name") or "").strip().lower()
            if (tc_id and tc_id in edit_call_ids) or tname in _EDIT_TOOL_NAMES:
                continue
            raw_txt = _extract_block_text(msg.get("content"))
            if raw_txt.lstrip().startswith("[SUPERSEDED:"):
                continue
            is_err = msg.get("is_error") is True
            mapped = call_index.get(tc_id) if tc_id else None
            is_chained = call_chained_index.get(tc_id, False) if tc_id else False
            if mapped:
                cand_evs = mapped
            else:
                det_fb = call_detail_index.get(tc_id, "full") if tc_id else "full"
                cand_evs = _classify_text_signature(raw_txt, default_detail=det_fb)
                if not is_chained:
                    m_cmd = _CMD_PROMPT_RE.match(raw_txt)
                    if m_cmd and raw_txt.lstrip().startswith("$ "):
                        _, is_chained = _analyze_shell_command(m_cmd.group(1))
            if not cand_evs:
                continue
            kinds_in_slot = {k for k, _p in cand_evs}
            slot_kind = next(iter(kinds_in_slot)) if len(kinds_in_slot) == 1 else "chained"
            if _is_error_tool_result(raw_txt, is_error_flag=is_err, kind=slot_kind, is_chained=is_chained):
                continue
            for kind, payload in cand_evs:
                events.append((idx, None, kind, payload))
            continue

        if role == "user":
            content = msg.get("content")
            if isinstance(content, list):
                for p_idx, item in enumerate(content):
                    if not isinstance(item, Mapping):
                        continue
                    if str(item.get("type") or "").lower() != "tool_result":
                        continue
                    tc_id = str(item.get("tool_use_id") or "")
                    if tc_id and tc_id in edit_call_ids:
                        continue
                    raw_txt = _extract_block_text(item.get("content"))
                    if raw_txt.lstrip().startswith("[SUPERSEDED:"):
                        continue
                    is_err = item.get("is_error") is True
                    mapped = call_index.get(tc_id) if tc_id else None
                    is_chained = call_chained_index.get(tc_id, False) if tc_id else False
                    if mapped:
                        cand_evs = mapped
                    else:
                        det_fb = call_detail_index.get(tc_id, "full") if tc_id else "full"
                        cand_evs = _classify_text_signature(raw_txt, default_detail=det_fb)
                        if not is_chained:
                            m_cmd = _CMD_PROMPT_RE.match(raw_txt)
                            if m_cmd and raw_txt.lstrip().startswith("$ "):
                                _, is_chained = _analyze_shell_command(m_cmd.group(1))
                    if not cand_evs:
                        continue
                    kinds_in_slot = {k for k, _p in cand_evs}
                    slot_kind = next(iter(kinds_in_slot)) if len(kinds_in_slot) == 1 else "chained"
                    if _is_error_tool_result(raw_txt, is_error_flag=is_err, kind=slot_kind, is_chained=is_chained):
                        continue
                    for kind, payload in cand_evs:
                        events.append((idx, p_idx, kind, payload))

    # Group events by `(msg_idx, part_idx)` and check whether EVERY event in the slot is covered later.
    slot_events: dict[tuple[int, int | None], list[tuple[str, str, int]]] = {}
    for idx_i, (m_idx, p_idx, kind, payload) in enumerate(events):
        pos_i = (m_idx, -1 if p_idx is None else p_idx)
        covering_msg_idx = -1
        for idx_j in range(idx_i + 1, len(events)):
            m_j, p_j, kind_j, payload_j = events[idx_j]
            if kind_j != kind:
                continue
            pos_j = (m_j, -1 if p_j is None else p_j)
            if pos_j <= pos_i:
                continue
            if kind == "file_read":
                if _read_covers(payload_j, payload):
                    if m_j > covering_msg_idx:
                        covering_msg_idx = m_j
            elif payload_j == payload:
                if m_j > covering_msg_idx:
                    covering_msg_idx = m_j

        if covering_msg_idx >= 0:
            slot_events.setdefault((m_idx, p_idx), []).append((kind, _event_display_key(kind, payload), covering_msg_idx))
        else:
            slot_events.setdefault((m_idx, p_idx), []).append(("__KEEP__", "", -1))

    pruned_count = 0
    tokens_pruned = 0
    superseded_kinds: dict[str, int] = {}

    for (m_idx, p_idx), s_evs in slot_events.items():
        if any(k == "__KEEP__" for k, _, _ in s_evs):
            continue
        kind, key, _ = s_evs[0]
        new_idx = max(cov_idx for _, _, cov_idx in s_evs)
        if len(s_evs) > 1:
            key = f"{key} (+{len(s_evs) - 1} more)"
        msg = pruned_msgs[m_idx]
        if p_idx is None:
            raw_txt = _extract_block_text(msg.get("content"))
        else:
            raw_txt = _extract_block_text(msg["content"][p_idx].get("content"))
        if len(raw_txt) < min_chars:
            continue
        old_toks = _est_tokens(raw_txt)
        placeholder = f"[SUPERSEDED: {kind} {key} (turn {m_idx} -> {new_idx}, ~{old_toks} tok pruned)]"
        new_toks = _est_tokens(placeholder)
        saved = max(0, old_toks - new_toks)
        if saved <= 0:
            continue
        placeholder = f"[SUPERSEDED: {kind} {key} (turn {m_idx} -> {new_idx}, ~{saved} tok pruned)]"
        if p_idx is None:
            msg["content"] = _replace_content_text_preserving_nontext(msg.get("content"), placeholder)
        else:
            tr_item = msg["content"][p_idx]
            tr_item["content"] = _replace_content_text_preserving_nontext(tr_item.get("content"), placeholder)
        pruned_count += 1
        tokens_pruned += saved
        superseded_kinds[kind] = superseded_kinds.get(kind, 0) + 1

    return {
        "messages": pruned_msgs,
        "pruned_count": pruned_count,
        "tokens_pruned": tokens_pruned,
        "superseded_kinds": superseded_kinds,
    }


__all__ = ["prune_superseded_enabled", "prune_superseded_tool_outputs"]
