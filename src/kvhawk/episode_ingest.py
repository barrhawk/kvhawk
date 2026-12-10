"""Agentic Log Internalizer for fast log-to-log search across AI agents.

Distills noisy raw agent transcripts (`pi`, `claude`, `agy`, `codex`, `colab_queue`,
and generic JSONL logs) into compact, secret-scrubbed `EpisodeCard` records with
incremental watermarks and weighted BM25 lexical search.

Pure Python stdlib only — zero PyTorch / transformers / triton dependencies.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

VALID_AGENTS: frozenset[str] = frozenset({
    "pi",
    "claude",
    "agy",
    "codex",
    "colab_queue",
    "generic",
})

VALID_VERDICTS: frozenset[str] = frozenset({
    "PASS",
    "FAIL",
    "ERROR",
    "INFO",
})

_AGENT_ALIASES: dict[str, str] = {
    "pi": "pi",
    "claude": "claude",
    "claude_code": "claude",
    "claude-code": "claude",
    "agy": "agy",
    "antigravity": "agy",
    "antigravity-cli": "agy",
    "codex": "codex",
    "colab": "colab_queue",
    "colab_queue": "colab_queue",
    "colab-queue": "colab_queue",
    "generic": "generic",
}

# ---------------------------------------------------------------------------
# Secret Scrubber (pure stdlib, applied before persisting any EpisodeCard)
# ---------------------------------------------------------------------------

_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_URL_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@\"']+:)(?!//)([^@\s/\"']+)(@)")
_KV_SECRET_RE = re.compile(
    r"(?i)\b((?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|secret[_-]?key|password|passwd)"
    r"\s*[:=]\s*['\"]?)([A-Za-z0-9._~+/=-]{10,})(['\"]?)"
)

_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    # OpenAI / Anthropic / generic sk-* tokens
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    # GitHub classic & fine-grained PATs
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{14,}\b"),
    # Google / Gemini API keys
    re.compile(r"\bAIza[0-9A-Za-z_-]{12,}\b"),
    # AWS Access Key IDs
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{12,20}\b"),
    # HuggingFace tokens
    re.compile(r"\bhf_[A-Za-z0-9]{12,}\b"),
    # Slack tokens
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    # Stripe live/test keys
    re.compile(r"\b(?:rk|pk)_(?:live|test)_[0-9a-zA-Z]{10,}\b"),
    # NPM tokens
    re.compile(r"\bnpm_[A-Za-z0-9]{12,}\b"),
    # PyPI tokens
    re.compile(r"\bpypi-[A-Za-z0-9_-]{16,}\b"),
)


def scrub_secrets(text: str) -> str:
    """Redact API keys, bearer tokens, PATs, AWS keys, and credentials from `text`."""
    if not text:
        return ""
    out = str(text)
    if "PRIVATE KEY-----" in out:
        out = _PRIVATE_KEY_RE.sub("[REDACTED_PRIVATE_KEY]", out)
    out = _BEARER_RE.sub(r"\1[REDACTED_SECRET]", out)
    out = _URL_CRED_RE.sub(r"\1[REDACTED_SECRET]\3", out)
    for pat in _TOKEN_PATTERNS:
        out = pat.sub("[REDACTED_SECRET]", out)
    out = _KV_SECRET_RE.sub(
        lambda m: (
            m.group(0)
            if m.group(2).startswith("[REDACTED")
            else f"{m.group(1)}[REDACTED_SECRET]{m.group(3)}"
        ),
        out,
    )
    return out


# ---------------------------------------------------------------------------
# Noise Stripping & Distillation Helpers
# ---------------------------------------------------------------------------

_SYSTEM_XML_BLOCK_RE = re.compile(
    r"<(?P<tag>system-reminder|system_instruction|system-instruction|tools|rules|docs|addendum|"
    r"mcp_servers|environment_details|ide_opened_file|ide_selection|local-command-caveat|"
    r"user-prompt-submit-hook|antml_thinking|thinking)(?:\s[^>]*)?>[\s\S]*?</(?P=tag)>",
    re.IGNORECASE,
)
_CWD_TAG_RE = re.compile(r"<cwd>\s*([\s\S]*?)\s*</cwd>", re.IGNORECASE)
_DATA_URI_RE = re.compile(r"data:[a-zA-Z0-9.+/-]+;base64,[A-Za-z0-9+/=\s]{40,}")
_LONG_BASE64_RE = re.compile(r"\b[A-Za-z0-9+/]{160,}={0,2}\b")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_WS_RE = re.compile(r"\s+")

_EXCEPTION_LINE_RE = re.compile(
    r"(?:^|\n)\s*([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Failure|Fault|Panic):\s*[^\n]{1,220})"
)
_PYTEST_FAIL_RE = re.compile(r"(?:^|\n)\s*(FAILED\s+[^\n]{1,220})")
_GENERIC_ERR_LINE_RE = re.compile(
    r"(?:^|\n)\s*((?:ERROR|FATAL|panic|error\[E\d+\])[:\s][^\n]{1,220})"
)
_PYTEST_PASS_RE = re.compile(r"\b(\d+\s+passed)\b", re.IGNORECASE)

_SHELL_TOOLS: frozenset[str] = frozenset({
    "bash",
    "shell",
    "sh",
    "exec",
    "run_command",
    "execute_command",
    "terminal",
    "local_shell",
    "container.exec",
    "cmd",
})

_FILE_ARG_KEYS: tuple[str, ...] = (
    "path",
    "file_path",
    "rel_path",
    "target_file",
    "TargetFile",
    "notebook_path",
    "file",
    "out_path",
    "source_path",
)
_FILE_LIST_ARG_KEYS: tuple[str, ...] = (
    "paths",
    "files",
    "changed_files",
)
_CMD_ARG_KEYS: tuple[str, ...] = (
    "command",
    "cmd",
    "CommandLine",
    "script",
)

_CODEMODE_PATH_RE = re.compile(r"""\bpath\s*:\s*["']([^"'\n]{1,240})["']""")
_CODEMODE_CMD_RE = re.compile(r"""\bcommand\s*:\s*["'`]([^"'`\n]{1,200})["'`]""")
_MD_PATH_RE = re.compile(
    r"(?:`|\b)((?:src|tests|scripts|benchmarks|docs|results|configs|receipts)/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+)(?:`|\b)"
)


def _default_host() -> str:
    env_host = os.environ.get("KVHAWK_HOST", "").strip()
    if env_host:
        return env_host
    try:
        node = platform.node().strip()
    except Exception:
        node = ""
    return node or "localhost"


def _kvhawk_home_dir() -> Path:
    env_home = os.environ.get("KVHAWK_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser()
    try:
        return Path.home() / ".kvhawk"
    except RuntimeError:
        return Path(tempfile.gettempdir()) / ".kvhawk"


def default_agent_logs_dir() -> Path:
    """Return default store directory for distilled episode cards (`$KVHAWK_HOME/agent_logs`)."""
    env_dir = os.environ.get("KVHAWK_AGENT_LOGS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return _kvhawk_home_dir() / "agent_logs"


def _normalize_agent(agent: str | None) -> str:
    if not agent:
        return "generic"
    key = str(agent).strip().lower()
    return _AGENT_ALIASES.get(key, key if key in VALID_AGENTS else "generic")


def _normalize_verdict(verdict: Any) -> str:
    if verdict is None:
        return "INFO"
    if isinstance(verdict, bool):
        return "PASS" if verdict else "FAIL"
    s = str(verdict).strip().upper()
    if s in VALID_VERDICTS:
        return s
    if s in ("OK", "PASSED", "SUCCESS", "SUCCEEDED", "COMPLETED", "DONE", "GO", "TRUE"):
        return "PASS"
    if s in ("FAILED", "FAILURE", "BLOCKED", "NO-GO", "NOGO", "FALSE", "REJECTED"):
        return "FAIL"
    if s in ("ERR", "EXCEPTION", "CRASH", "CRASHED", "TIMEOUT", "TIMED_OUT", "ABORTED"):
        return "ERROR"
    return "INFO"


def _normalize_ts(ts_val: Any, fallback_mtime: float | None = None) -> str:
    if isinstance(ts_val, str) and ts_val.strip():
        s = ts_val.strip()
        if s.isdigit():
            try:
                ts_val = int(s)
            except ValueError:
                return s
        else:
            return s
    if isinstance(ts_val, (int, float)) and not isinstance(ts_val, bool):
        val = float(ts_val)
        if val > 1e14:  # nanoseconds or microseconds
            val = val / (1e9 if val > 1e17 else 1e6)
        elif val > 1e11:  # milliseconds
            val = val / 1000.0
        if val > 0:
            try:
                return datetime.fromtimestamp(val, tz=timezone.utc).isoformat()
            except (OverflowError, OSError, ValueError):
                pass
    if fallback_mtime is not None:
        try:
            return datetime.fromtimestamp(float(fallback_mtime), tz=timezone.utc).isoformat()
        except (OverflowError, OSError, ValueError):
            pass
    return datetime.now(timezone.utc).isoformat()


def _strip_noise(text: str) -> str:
    if not text:
        return ""
    s = _ANSI_RE.sub("", str(text))
    s = _SYSTEM_XML_BLOCK_RE.sub(" ", s)
    s = _CWD_TAG_RE.sub(" ", s)
    s = _DATA_URI_RE.sub("[DATA_URI]", s)
    s = _LONG_BASE64_RE.sub("[BLOB]", s)
    return s.strip()


def _compact_line(text: str, max_chars: int = 280) -> str:
    cleaned = _WS_RE.sub(" ", _strip_noise(text)).strip()
    cleaned = scrub_secrets(cleaned)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(1, max_chars - 3)].rstrip() + "..."


def _dedup_keep_order(items: Iterable[str], limit: int = 25, max_item_chars: int = 200) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        s = scrub_secrets(_WS_RE.sub(" ", str(raw or "")).strip())
        if not s:
            continue
        if len(s) > max_item_chars:
            s = s[: max_item_chars - 3].rstrip() + "..."
        if s not in seen:
            seen.add(s)
            out.append(s)
            if len(out) >= limit:
                break
    return out


def _extract_error_sig(text: str) -> tuple[str, bool]:
    """Return `(error_signature, is_test_fail)` from tool output or error message."""
    if not text:
        return "", False
    cleaned = _ANSI_RE.sub("", str(text))
    m_fail = _PYTEST_FAIL_RE.search(cleaned)
    if m_fail:
        return _compact_line(m_fail.group(1), 180), True
    m_exc = _EXCEPTION_LINE_RE.search(cleaned)
    if m_exc:
        sig = _compact_line(m_exc.group(1), 180)
        is_assert = sig.startswith("AssertionError")
        return sig, is_assert
    m_err = _GENERIC_ERR_LINE_RE.search(cleaned)
    if m_err:
        return _compact_line(m_err.group(1), 180), False
    if "FAILED" in cleaned and ("pytest" in cleaned.lower() or "test_" in cleaned):
        for ln in cleaned.splitlines():
            if "FAILED" in ln or "AssertionError" in ln:
                return _compact_line(ln, 180), True
    return "", False


def _extract_text_from_content(content: Any, *, include_thinking: bool = False) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        ctype = str(content.get("type") or "")
        if ctype in ("thinking", "redacted_thinking") and not include_thinking:
            return ""
        if isinstance(content.get("text"), str):
            return content["text"]
        if isinstance(content.get("content"), (str, list)):
            return _extract_text_from_content(content["content"], include_thinking=include_thinking)
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                ctype = str(item.get("type") or "")
                if ctype in ("thinking", "redacted_thinking") and not include_thinking:
                    continue
                if ctype in ("toolCall", "tool_use", "tool_result", "image", "image_url"):
                    continue
                txt = item.get("text") or item.get("output_text") or item.get("input_text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt)
        return "\n".join(parts)
    return ""


def _parse_tool_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def _extract_tool_touch(tool_name: str, raw_args: Any, files_out: list[str], cmds_out: list[str]) -> None:
    tname = str(tool_name or "").strip()
    tlow = tname.lower()
    args = _parse_tool_args(raw_args)
    if not args:
        return

    for k in _FILE_ARG_KEYS:
        val = args.get(k)
        if isinstance(val, str) and val.strip():
            files_out.append(val.strip())
    for lk in _FILE_LIST_ARG_KEYS:
        lval = args.get(lk)
        if isinstance(lval, list):
            for item in lval:
                if isinstance(item, str) and item.strip():
                    files_out.append(item.strip())
    spans = args.get("spans")
    if isinstance(spans, list):
        for sp in spans:
            if isinstance(sp, dict) and isinstance(sp.get("rel_path"), str):
                files_out.append(sp["rel_path"].strip())

    is_shell = tlow in _SHELL_TOOLS or any(tlow.endswith(f"__{s}") for s in _SHELL_TOOLS)
    for ck in _CMD_ARG_KEYS:
        cval = args.get(ck)
        if isinstance(cval, str) and cval.strip() and (is_shell or ck in ("command", "CommandLine")):
            cmds_out.append(cval.strip())
        elif isinstance(cval, list) and cval and all(isinstance(x, str) for x in cval):
            cmds_out.append(" ".join(cval))

    if tlow == "codemode" and isinstance(args.get("code"), str):
        code_s = args["code"]
        for mp in _CODEMODE_PATH_RE.findall(code_s):
            files_out.append(mp)
        for mc in _CODEMODE_CMD_RE.findall(code_s):
            cmds_out.append(mc)


def _accumulate_usage(bill: dict[str, int], usage: Any) -> None:
    if not isinstance(usage, dict):
        return
    in_tok = int(
        usage.get("input_tokens")
        or usage.get("input")
        or usage.get("prompt_tokens")
        or 0
    )
    out_tok = int(
        usage.get("output_tokens")
        or usage.get("output")
        or usage.get("completion_tokens")
        or 0
    )
    cr_tok = int(
        usage.get("cache_read_input_tokens")
        or usage.get("cacheRead")
        or usage.get("cached_tokens")
        or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        if isinstance(usage.get("prompt_tokens_details"), dict)
        else (usage.get("cache_read_input_tokens") or usage.get("cacheRead") or usage.get("cached_tokens") or 0)
    )
    cw_tok = int(
        usage.get("cache_creation_input_tokens")
        or usage.get("cacheWrite")
        or 0
    )
    tot_tok = int(
        usage.get("total_tokens")
        or usage.get("totalTokens")
        or (in_tok + out_tok + cr_tok + cw_tok)
    )
    if in_tok:
        bill["input_tokens"] = bill.get("input_tokens", 0) + in_tok
    if out_tok:
        bill["output_tokens"] = bill.get("output_tokens", 0) + out_tok
    if cr_tok:
        bill["cache_read_tokens"] = bill.get("cache_read_tokens", 0) + cr_tok
    if cw_tok:
        bill["cache_write_tokens"] = bill.get("cache_write_tokens", 0) + cw_tok
    if tot_tok:
        bill["total_tokens"] = bill.get("total_tokens", 0) + tot_tok


def _make_episode_id(agent: str, session_id: str, turn_idx: int, source_seed: str) -> str:
    ag = _normalize_agent(agent)
    digest = hashlib.sha256(
        f"{ag}|{session_id}|{turn_idx}|{source_seed}".encode("utf-8", errors="replace")
    ).hexdigest()[:16]
    return f"{ag}-{digest}"


# ---------------------------------------------------------------------------
# EpisodeCard Dataclass
# ---------------------------------------------------------------------------


@dataclass
class EpisodeCard:
    """Distilled, secret-scrubbed single-turn / single-episode forensic card."""

    episode_id: str
    host: str
    agent: str
    repo: str
    ts: str
    session_id: str
    turn_idx: int
    goal: str
    files_touched: list[str] = field(default_factory=list)
    commands_run: list[str] = field(default_factory=list)
    verdict: str = "INFO"
    error_sig: str = ""
    summary: str = ""
    token_bill: dict[str, int] = field(default_factory=dict)
    source_ref: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeCard:
        raw_bill = data.get("token_bill")
        bill: dict[str, int] = {}
        if isinstance(raw_bill, dict):
            for k, v in raw_bill.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    bill[str(k)] = int(v)
        return cls(
            episode_id=str(data.get("episode_id") or ""),
            host=str(data.get("host") or "localhost"),
            agent=_normalize_agent(str(data.get("agent") or "generic")),
            repo=str(data.get("repo") or ""),
            ts=str(data.get("ts") or ""),
            session_id=str(data.get("session_id") or ""),
            turn_idx=int(data.get("turn_idx") or 0),
            goal=str(data.get("goal") or ""),
            files_touched=[str(x) for x in (data.get("files_touched") or []) if str(x)],
            commands_run=[str(x) for x in (data.get("commands_run") or []) if str(x)],
            verdict=_normalize_verdict(data.get("verdict")),
            error_sig=str(data.get("error_sig") or ""),
            summary=str(data.get("summary") or ""),
            token_bill=bill,
            source_ref=str(data.get("source_ref") or ""),
        )

    def to_markdown(self) -> str:
        lines = [
            f"# [{self.agent}] [{self.verdict}] {self.goal or self.episode_id}",
            "",
            f"- **episode_id**: `{self.episode_id}`",
            f"- **host**: `{self.host}` | **agent**: `{self.agent}` | **verdict**: `{self.verdict}`",
            f"- **repo**: `{self.repo or '-'}`",
            f"- **session_id**: `{self.session_id}` (turn `{self.turn_idx}`)",
            f"- **ts**: `{self.ts}`",
            f"- **source_ref**: `{self.source_ref}`",
        ]
        if self.token_bill:
            bill_str = ", ".join(f"{k}={v}" for k, v in sorted(self.token_bill.items()))
            lines.append(f"- **token_bill**: {bill_str}")
        if self.error_sig:
            lines.append(f"- **error_sig**: `{self.error_sig}`")
        if self.files_touched:
            lines.append(f"- **files_touched**: {', '.join(f'`{p}`' for p in self.files_touched)}")
        if self.commands_run:
            lines.append("- **commands_run**:")
            for cmd in self.commands_run:
                lines.append(f"  - `{cmd}`")
        if self.summary:
            lines.extend(["", "## Summary", self.summary])
        lines.append("")
        return "\n".join(lines)


def scrub_episode_card(card: EpisodeCard) -> EpisodeCard:
    """Return a secret-scrubbed, normalized copy of `card` safe for disk persistence."""
    clean_bill: dict[str, int] = {}
    for k, v in (card.token_bill or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            clean_bill[scrub_secrets(str(k))] = int(v)
    return EpisodeCard(
        episode_id=re.sub(r"[^A-Za-z0-9_.-]", "_", scrub_secrets(card.episode_id)) or "episode-unknown",
        host=scrub_secrets(card.host or "localhost"),
        agent=_normalize_agent(card.agent),
        repo=scrub_secrets(card.repo or ""),
        ts=scrub_secrets(card.ts or ""),
        session_id=scrub_secrets(card.session_id or ""),
        turn_idx=int(card.turn_idx or 0),
        goal=scrub_secrets(card.goal or ""),
        files_touched=_dedup_keep_order(card.files_touched or (), limit=30, max_item_chars=220),
        commands_run=_dedup_keep_order(card.commands_run or (), limit=20, max_item_chars=200),
        verdict=_normalize_verdict(card.verdict),
        error_sig=scrub_secrets(card.error_sig or ""),
        summary=scrub_secrets(card.summary or ""),
        token_bill=clean_bill,
        source_ref=scrub_secrets(card.source_ref or ""),
    )


# ---------------------------------------------------------------------------
# Turn Builder Shared by Interactive Session Parsers (pi / claude / codex)
# ---------------------------------------------------------------------------


class _TurnAccumulator:
    def __init__(
        self,
        *,
        agent: str,
        host: str,
        session_id: str,
        repo: str,
        turn_idx: int,
        ts: str,
        goal: str,
        start_line: int,
        path_str: str,
    ) -> None:
        self.agent = agent
        self.host = host
        self.session_id = session_id
        self.repo = repo
        self.turn_idx = turn_idx
        self.ts = ts
        self.goal = goal
        self.start_line = start_line
        self.end_line = start_line
        self.path_str = path_str
        self.files: list[str] = []
        self.commands: list[str] = []
        self.assistant_texts: list[str] = []
        self.token_bill: dict[str, int] = {}
        self.had_action: bool = False
        self.unresolved_status: str = ""  # "", "FAIL", "ERROR"
        self.last_error_sig: str = ""

    def record_tool_result(self, text: str, *, is_error: bool = False, exit_code: int | None = None) -> None:
        self.had_action = True
        sig, is_test_fail = _extract_error_sig(text)
        failed_exit = exit_code is not None and exit_code != 0
        if is_error or failed_exit or sig:
            if not sig:
                first_ln = next((ln.strip() for ln in str(text).splitlines() if ln.strip()), "")
                if failed_exit:
                    sig = _compact_line(f"exit_code={exit_code}: {first_ln}", 180)
                elif first_ln:
                    sig = _compact_line(first_ln, 180)
                else:
                    sig = "tool execution error"
            self.last_error_sig = sig
            if is_test_fail or (failed_exit and ("pytest" in text.lower() or "failed" in text.lower())):
                self.unresolved_status = "FAIL"
            else:
                self.unresolved_status = "ERROR" if is_error or not is_test_fail else "FAIL"
        else:
            # Clean tool completion or passing test clears unresolved failure status
            if _PYTEST_PASS_RE.search(text) or exit_code == 0 or (not is_error and text.strip()):
                if self.unresolved_status in ("FAIL", "ERROR"):
                    # Keep last_error_sig for forensic searchability, mark turn resolved if test/cmd passed
                    if _PYTEST_PASS_RE.search(text) or exit_code == 0:
                        self.unresolved_status = ""

    def finalize(self) -> EpisodeCard:
        if self.unresolved_status in ("FAIL", "ERROR"):
            verdict = self.unresolved_status
        elif self.had_action or self.assistant_texts:
            verdict = "PASS"
        else:
            verdict = "INFO"

        summary_src = ""
        for cand in reversed(self.assistant_texts):
            c_clean = _compact_line(cand, 360)
            if c_clean:
                summary_src = c_clean
                break
        if not summary_src:
            parts: list[str] = []
            if self.files:
                parts.append(f"touched {len(set(self.files))} file(s)")
            if self.commands:
                parts.append(f"ran {len(set(self.commands))} command(s)")
            if self.last_error_sig:
                parts.append(self.last_error_sig)
            summary_src = "; ".join(parts) if parts else self.goal

        line_ref = (
            f"{self.path_str}#L{self.start_line}"
            if self.end_line <= self.start_line
            else f"{self.path_str}#L{self.start_line}-L{self.end_line}"
        )
        ep_id = _make_episode_id(
            self.agent,
            self.session_id,
            self.turn_idx,
            f"{Path(self.path_str).name}:{self.start_line}",
        )
        return scrub_episode_card(
            EpisodeCard(
                episode_id=ep_id,
                host=self.host,
                agent=self.agent,
                repo=self.repo,
                ts=self.ts,
                session_id=self.session_id,
                turn_idx=self.turn_idx,
                goal=_compact_line(self.goal, 280),
                files_touched=self.files,
                commands_run=self.commands,
                verdict=verdict,
                error_sig=self.last_error_sig,
                summary=_compact_line(summary_src, 360),
                token_bill=self.token_bill,
                source_ref=line_ref,
            )
        )


# ---------------------------------------------------------------------------
# 1. Pi Session Parser (`~/.pi/agent/sessions/**/*.jsonl`)
# ---------------------------------------------------------------------------


def parse_pi_session_jsonl(path: str | Path, *, host: str | None = None) -> list[EpisodeCard]:
    """Parse a `pi` coding agent `.jsonl` session transcript into distilled `EpisodeCard`s."""
    p = Path(path).expanduser()
    if not p.is_file():
        return []
    resolved_host = host or _default_host()
    mtime = p.stat().st_mtime
    path_str = str(p)
    session_id = p.stem
    repo = ""
    session_ts = _normalize_ts(None, fallback_mtime=mtime)

    cards: list[EpisodeCard] = []
    cur: _TurnAccumulator | None = None
    turn_idx = 0

    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for lineno, raw_line in enumerate(fh, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue

            rtype = str(rec.get("type") or "")
            if rtype == "session":
                if rec.get("id"):
                    session_id = str(rec["id"])
                if rec.get("cwd"):
                    repo = str(rec["cwd"])
                if rec.get("timestamp"):
                    session_ts = _normalize_ts(rec["timestamp"], fallback_mtime=mtime)
                continue

            if rtype in ("model_change", "thinking_level_change", "compaction", "system", "custom"):
                continue

            msg = rec.get("message") if isinstance(rec.get("message"), dict) else rec
            role = str(msg.get("role") or rtype or "").strip()
            rec_ts = _normalize_ts(rec.get("timestamp") or msg.get("timestamp") or session_ts, fallback_mtime=mtime)
            if rec.get("cwd") and not repo:
                repo = str(rec["cwd"])

            if role in ("system", "developer"):
                if not repo:
                    raw_sys = _extract_text_from_content(msg.get("content"))
                    m_cwd = _CWD_TAG_RE.search(raw_sys)
                    if m_cwd:
                        repo = m_cwd.group(1).strip()
                continue

            if role == "user":
                raw_text = _extract_text_from_content(msg.get("content"))
                if not repo:
                    m_cwd = _CWD_TAG_RE.search(raw_text)
                    if m_cwd:
                        repo = m_cwd.group(1).strip()
                goal = _compact_line(raw_text, 280)
                if not goal:
                    continue
                if cur is not None:
                    cards.append(cur.finalize())
                turn_idx += 1
                cur = _TurnAccumulator(
                    agent="pi",
                    host=resolved_host,
                    session_id=session_id,
                    repo=repo,
                    turn_idx=turn_idx,
                    ts=rec_ts,
                    goal=goal,
                    start_line=lineno,
                    path_str=path_str,
                )
                continue

            if cur is None:
                continue
            cur.end_line = lineno
            if repo and not cur.repo:
                cur.repo = repo

            if role == "assistant":
                _accumulate_usage(cur.token_bill, msg.get("usage") or rec.get("usage"))
                content = msg.get("content")
                if isinstance(content, list):
                    for item in content:
                        if not isinstance(item, dict):
                            continue
                        itype = str(item.get("type") or "")
                        if itype == "text" and isinstance(item.get("text"), str) and item["text"].strip():
                            cur.assistant_texts.append(item["text"])
                        elif itype in ("toolCall", "tool_use"):
                            cur.had_action = True
                            _extract_tool_touch(
                                str(item.get("name") or ""),
                                item.get("arguments") if "arguments" in item else item.get("input"),
                                cur.files,
                                cur.commands,
                            )
                elif isinstance(content, str) and content.strip():
                    cur.assistant_texts.append(content)

                stop_reason = str(msg.get("stopReason") or msg.get("stop_reason") or "")
                err_msg = str(msg.get("errorMessage") or msg.get("error") or "")
                if stop_reason == "error" or err_msg:
                    cur.unresolved_status = "ERROR"
                    if err_msg:
                        cur.last_error_sig = _compact_line(err_msg, 180)
                    elif not cur.last_error_sig:
                        cur.last_error_sig = "assistant stopReason=error"

            elif role in ("toolResult", "tool"):
                is_err = bool(msg.get("isError") or msg.get("is_error") or rec.get("isError"))
                raw_out = _extract_text_from_content(msg.get("content") or msg.get("output") or "")
                exit_code: int | None = None
                details = msg.get("details")
                if isinstance(details, dict) and isinstance(details.get("exitCode"), int):
                    exit_code = int(details["exitCode"])
                elif isinstance(msg.get("exit_code"), int):
                    exit_code = int(msg["exit_code"])
                cur.record_tool_result(raw_out[:4000], is_error=is_err, exit_code=exit_code)

    if cur is not None:
        cards.append(cur.finalize())
    return cards


# ---------------------------------------------------------------------------
# 2. Claude Code Session Parser (`~/.claude/projects/**/*.jsonl`)
# ---------------------------------------------------------------------------


def parse_claude_session_jsonl(path: str | Path, *, host: str | None = None) -> list[EpisodeCard]:
    """Parse a Claude Code `.jsonl` project transcript into distilled `EpisodeCard`s."""
    p = Path(path).expanduser()
    if not p.is_file():
        return []
    resolved_host = host or _default_host()
    mtime = p.stat().st_mtime
    path_str = str(p)
    session_id = p.stem
    repo = ""

    cards: list[EpisodeCard] = []
    cur: _TurnAccumulator | None = None
    turn_idx = 0

    _SKIP_TYPES = frozenset({
        "file-history-snapshot",
        "attachment",
        "mode",
        "permission-mode",
        "system",
        "ai-title",
        "last-prompt",
        "progress",
        "queue-operation",
    })

    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for lineno, raw_line in enumerate(fh, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue

            if rec.get("sessionId"):
                session_id = str(rec["sessionId"])
            if rec.get("cwd"):
                repo = str(rec["cwd"])

            rtype = str(rec.get("type") or "")
            if rtype in _SKIP_TYPES:
                continue

            msg = rec.get("message") if isinstance(rec.get("message"), dict) else rec
            role = str(msg.get("role") or rtype or "").strip()
            rec_ts = _normalize_ts(rec.get("timestamp") or msg.get("timestamp"), fallback_mtime=mtime)

            if role == "user":
                content = msg.get("content")
                # In Claude Code logs, tool_result callbacks are emitted inside role=="user" envelopes.
                tool_results: list[dict[str, Any]] = []
                user_text_parts: list[str] = []
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict):
                            itype = str(item.get("type") or "")
                            if itype == "tool_result":
                                tool_results.append(item)
                            elif itype == "text" and isinstance(item.get("text"), str):
                                user_text_parts.append(item["text"])
                        elif isinstance(item, str):
                            user_text_parts.append(item)
                elif isinstance(content, str):
                    user_text_parts.append(content)

                if tool_results and not "".join(user_text_parts).strip():
                    if cur is not None:
                        cur.end_line = lineno
                        for tr in tool_results:
                            is_err = bool(tr.get("is_error") or tr.get("isError"))
                            tr_txt = _extract_text_from_content(tr.get("content") or "")
                            cur.record_tool_result(tr_txt[:4000], is_error=is_err)
                    continue

                goal = _compact_line("\n".join(user_text_parts), 280)
                if not goal:
                    continue
                if cur is not None:
                    cards.append(cur.finalize())
                turn_idx += 1
                cur = _TurnAccumulator(
                    agent="claude",
                    host=resolved_host,
                    session_id=session_id,
                    repo=repo,
                    turn_idx=turn_idx,
                    ts=rec_ts,
                    goal=goal,
                    start_line=lineno,
                    path_str=path_str,
                )
                for tr in tool_results:
                    is_err = bool(tr.get("is_error") or tr.get("isError"))
                    tr_txt = _extract_text_from_content(tr.get("content") or "")
                    cur.record_tool_result(tr_txt[:4000], is_error=is_err)
                continue

            if cur is None:
                continue
            cur.end_line = lineno
            if repo and not cur.repo:
                cur.repo = repo

            if role == "assistant":
                _accumulate_usage(cur.token_bill, msg.get("usage") or rec.get("usage"))
                content = msg.get("content")
                if isinstance(content, list):
                    for item in content:
                        if not isinstance(item, dict):
                            continue
                        itype = str(item.get("type") or "")
                        if itype == "text" and isinstance(item.get("text"), str) and item["text"].strip():
                            cur.assistant_texts.append(item["text"])
                        elif itype in ("tool_use", "toolCall"):
                            cur.had_action = True
                            _extract_tool_touch(
                                str(item.get("name") or ""),
                                item.get("input") if "input" in item else item.get("arguments"),
                                cur.files,
                                cur.commands,
                            )
                elif isinstance(content, str) and content.strip():
                    cur.assistant_texts.append(content)

                if rec.get("error") or msg.get("error"):
                    err_s = str(rec.get("error") or msg.get("error"))
                    cur.unresolved_status = "ERROR"
                    cur.last_error_sig = _compact_line(err_s, 180)

    if cur is not None:
        cards.append(cur.finalize())
    return cards


# ---------------------------------------------------------------------------
# 3. Antigravity (`agy`) History Parser (`~/.gemini/antigravity-cli/history.jsonl`)
# ---------------------------------------------------------------------------


def parse_agy_history_jsonl(path: str | Path, *, host: str | None = None) -> list[EpisodeCard]:
    """Parse Antigravity CLI `history.jsonl` (or session JSONL) into `EpisodeCard`s."""
    p = Path(path).expanduser()
    if not p.is_file():
        return []
    resolved_host = host or _default_host()
    mtime = p.stat().st_mtime
    path_str = str(p)

    cards: list[EpisodeCard] = []
    turn_counters: dict[str, int] = {}

    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for lineno, raw_line in enumerate(fh, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue

            sess_id = str(
                rec.get("conversationId")
                or rec.get("sessionId")
                or rec.get("session_id")
                or p.stem
            )
            repo = str(rec.get("workspace") or rec.get("cwd") or rec.get("repo") or "")
            ts = _normalize_ts(rec.get("timestamp") or rec.get("ts"), fallback_mtime=mtime)
            raw_goal = str(
                rec.get("display")
                or rec.get("goal")
                or rec.get("prompt")
                or rec.get("query")
                or rec.get("input")
                or ""
            )
            goal = _compact_line(raw_goal, 280)
            if not goal:
                continue

            turn_idx = turn_counters.get(sess_id, 0) + 1
            turn_counters[sess_id] = turn_idx

            files: list[str] = []
            for fk in ("files_touched", "files", "paths"):
                fv = rec.get(fk)
                if isinstance(fv, list):
                    files.extend(str(x) for x in fv if str(x).strip())
            cmds: list[str] = []
            for ck in ("commands_run", "commands"):
                cv = rec.get(ck)
                if isinstance(cv, list):
                    cmds.extend(str(x) for x in cv if str(x).strip())
            if isinstance(rec.get("command"), str) and rec["command"].strip():
                cmds.append(rec["command"].strip())

            bill: dict[str, int] = {}
            _accumulate_usage(bill, rec.get("usage") or rec.get("token_bill"))

            err_raw = str(rec.get("error_sig") or rec.get("error") or "")
            sig, is_fail = _extract_error_sig(err_raw)
            if err_raw and not sig:
                sig = _compact_line(err_raw, 180)

            if rec.get("verdict") is not None or rec.get("status") is not None:
                verdict = _normalize_verdict(rec.get("verdict") if rec.get("verdict") is not None else rec.get("status"))
            elif sig:
                verdict = "FAIL" if is_fail else "ERROR"
            elif rec.get("type") == "slash_command" or goal.startswith("/"):
                verdict = "INFO"
            elif rec.get("response") or rec.get("summary") or files or cmds:
                verdict = "PASS"
            else:
                verdict = "INFO"

            summary_raw = str(rec.get("summary") or rec.get("response") or rec.get("output") or "")
            summary = _compact_line(summary_raw, 360) if summary_raw.strip() else goal

            ep_id = _make_episode_id("agy", sess_id, turn_idx, f"{p.name}:{lineno}")
            cards.append(
                scrub_episode_card(
                    EpisodeCard(
                        episode_id=ep_id,
                        host=str(rec.get("host") or resolved_host),
                        agent="agy",
                        repo=repo,
                        ts=ts,
                        session_id=sess_id,
                        turn_idx=turn_idx,
                        goal=goal,
                        files_touched=files,
                        commands_run=cmds,
                        verdict=verdict,
                        error_sig=sig,
                        summary=summary,
                        token_bill=bill,
                        source_ref=f"{path_str}#L{lineno}",
                    )
                )
            )
    return cards


# ---------------------------------------------------------------------------
# 4. Colab Queue / Benchmark Receipt Parser (`receipts/*.json` / `*.md`)
# ---------------------------------------------------------------------------


def _card_from_receipt_dict(
    rec: dict[str, Any],
    *,
    p: Path,
    turn_idx: int,
    resolved_host: str,
    mtime: float,
    source_ref: str,
) -> EpisodeCard:
    sess_id = str(
        rec.get("session_id")
        or rec.get("job_id")
        or rec.get("run_id")
        or rec.get("receipt_id")
        or rec.get("id")
        or p.stem
    )
    rec_host = str(rec.get("host") or rec.get("gpu") or rec.get("device") or rec.get("runtime") or resolved_host)
    repo = str(rec.get("repo") or rec.get("workspace") or rec.get("project") or "")
    ts = _normalize_ts(
        rec.get("ts") or rec.get("timestamp") or rec.get("finished_at") or rec.get("created_at"),
        fallback_mtime=mtime,
    )
    goal_raw = str(
        rec.get("goal")
        or rec.get("task")
        or rec.get("title")
        or rec.get("benchmark")
        or rec.get("experiment")
        or rec.get("notebook")
        or rec.get("name")
        or p.stem
    )
    goal = _compact_line(goal_raw, 280)

    files: list[str] = []
    for fk in ("files_touched", "files", "artifacts", "outputs"):
        fv = rec.get(fk)
        if isinstance(fv, list):
            files.extend(str(x) for x in fv if isinstance(x, str) and x.strip())
    for sk in ("notebook", "notebook_path", "script", "artifact_path"):
        sv = rec.get(sk)
        if isinstance(sv, str) and sv.strip():
            files.append(sv.strip())

    cmds: list[str] = []
    for ck in ("commands_run", "commands"):
        cv = rec.get(ck)
        if isinstance(cv, list):
            cmds.extend(str(x) for x in cv if isinstance(x, str) and x.strip())
    for sck in ("command", "cmd", "entrypoint"):
        scv = rec.get(sck)
        if isinstance(scv, str) and scv.strip():
            cmds.append(scv.strip())

    err_raw = str(
        rec.get("error_sig")
        or rec.get("error")
        or rec.get("failure_reason")
        or rec.get("traceback")
        or rec.get("stderr")
        or ""
    )
    sig, is_fail = _extract_error_sig(err_raw)
    if err_raw and not sig:
        sig = _compact_line(err_raw, 180)

    if rec.get("verdict") is not None:
        verdict = _normalize_verdict(rec["verdict"])
    elif rec.get("status") is not None:
        verdict = _normalize_verdict(rec["status"])
    elif isinstance(rec.get("ok"), bool):
        verdict = "PASS" if rec["ok"] else "FAIL"
    elif isinstance(rec.get("passed"), bool):
        verdict = "PASS" if rec["passed"] else "FAIL"
    elif isinstance(rec.get("exit_code"), int):
        verdict = "PASS" if int(rec["exit_code"]) == 0 else "FAIL"
    elif sig:
        verdict = "FAIL" if is_fail else "ERROR"
    else:
        verdict = "PASS"

    summary_raw = str(rec.get("summary") or rec.get("conclusion") or rec.get("notes") or "")
    if not summary_raw:
        # Distill compact scalar metrics while skipping huge arrays/tensors
        scalars: list[str] = []
        metrics_src = rec.get("metrics") if isinstance(rec.get("metrics"), dict) else rec
        skip_k = {
            "goal", "task", "title", "summary", "host", "repo", "ts", "timestamp",
            "session_id", "job_id", "run_id", "verdict", "status", "error", "error_sig",
            "traceback", "stderr", "stdout", "files_touched", "commands_run",
        }
        for mk, mv in metrics_src.items():
            if mk in skip_k:
                continue
            if isinstance(mv, (int, float, bool)) or (isinstance(mv, str) and len(mv) <= 48):
                scalars.append(f"{mk}={mv}")
            if len(scalars) >= 8:
                break
        summary_raw = f"{goal} ({', '.join(scalars)})" if scalars else goal

    bill: dict[str, int] = {}
    _accumulate_usage(bill, rec.get("token_bill") or rec.get("usage"))

    ep_id = _make_episode_id("colab_queue", sess_id, turn_idx, f"{p.name}:{turn_idx}")
    return scrub_episode_card(
        EpisodeCard(
            episode_id=ep_id,
            host=rec_host,
            agent="colab_queue",
            repo=repo,
            ts=ts,
            session_id=sess_id,
            turn_idx=turn_idx,
            goal=goal,
            files_touched=files,
            commands_run=cmds,
            verdict=verdict,
            error_sig=sig,
            summary=_compact_line(summary_raw, 360),
            token_bill=bill,
            source_ref=source_ref,
        )
    )


def parse_colab_receipt(path: str | Path, *, host: str | None = None) -> list[EpisodeCard]:
    """Parse a Colab Queue / benchmark receipt (`.json` or `.md`) into `EpisodeCard`s."""
    p = Path(path).expanduser()
    if not p.is_file():
        return []
    resolved_host = host or _default_host()
    mtime = p.stat().st_mtime
    path_str = str(p)
    raw = p.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        return []

    if p.suffix.lower() in (".json", ".jsonl"):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Try line-delimited JSON receipts
            cards_l: list[EpisodeCard] = []
            for idx, ln in enumerate(raw.splitlines(), 1):
                if not ln.strip():
                    continue
                try:
                    item = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    cards_l.append(
                        _card_from_receipt_dict(
                            item,
                            p=p,
                            turn_idx=len(cards_l) + 1,
                            resolved_host=resolved_host,
                            mtime=mtime,
                            source_ref=f"{path_str}#L{idx}",
                        )
                    )
            return cards_l

        if isinstance(data, dict):
            for list_key in ("episodes", "runs", "receipts", "tasks"):
                sub = data.get(list_key)
                if isinstance(sub, list) and sub and all(isinstance(x, dict) for x in sub):
                    return [
                        _card_from_receipt_dict(
                            item,
                            p=p,
                            turn_idx=i + 1,
                            resolved_host=str(data.get("host") or resolved_host),
                            mtime=mtime,
                            source_ref=f"{path_str}#{list_key}[{i}]",
                        )
                        for i, item in enumerate(sub)
                    ]
            return [
                _card_from_receipt_dict(
                    data,
                    p=p,
                    turn_idx=1,
                    resolved_host=resolved_host,
                    mtime=mtime,
                    source_ref=path_str,
                )
            ]
        if isinstance(data, list):
            return [
                _card_from_receipt_dict(
                    item,
                    p=p,
                    turn_idx=i + 1,
                    resolved_host=resolved_host,
                    mtime=mtime,
                    source_ref=f"{path_str}#[{i}]",
                )
                for i, item in enumerate(data)
                if isinstance(item, dict)
            ]
        return []

    # Markdown receipt (`receipts/*.md`)
    lines = raw.splitlines()
    title = ""
    meta: dict[str, str] = {}
    prose: list[str] = []
    cmds: list[str] = []
    in_fence = False
    fence_lang = ""
    fence_buf: list[str] = []

    _META_RE = re.compile(r"^\s*[-*]?\s*\*\*([A-Za-z0-9_ /-]{2,32})\*\*\s*:\s*(.+)$")
    _KV_FRONT_RE = re.compile(r"^([A-Za-z0-9_-]{2,24})\s*:\s*(.+)$")

    for ln in lines:
        s = ln.strip()
        if s.startswith("```"):
            if not in_fence:
                in_fence = True
                fence_lang = s[3:].strip().lower()
                fence_buf = []
            else:
                if fence_lang in ("bash", "sh", "shell", "console", "zsh"):
                    for cln in fence_buf:
                        cs = cln.strip()
                        if cs and not cs.startswith("#"):
                            cmds.append(cs.lstrip("$ ").strip())
                in_fence = False
                fence_lang = ""
                fence_buf = []
            continue
        if in_fence:
            fence_buf.append(ln)
            continue
        if not title and s.startswith("#"):
            title = s.lstrip("#").strip()
            continue
        m_meta = _META_RE.match(s)
        if m_meta:
            meta[m_meta.group(1).strip().lower()] = m_meta.group(2).strip().strip("`")
            continue
        m_kv = _KV_FRONT_RE.match(s)
        if m_kv and m_kv.group(1).lower() in ("verdict", "status", "host", "gpu", "date", "timestamp", "repo", "session_id", "job_id"):
            meta[m_kv.group(1).lower()] = m_kv.group(2).strip().strip("`")
            continue
        if s and not s.startswith(("#", "|---", "---")):
            prose.append(s)

    files = _MD_PATH_RE.findall(raw)
    sig, is_fail = _extract_error_sig(raw)
    raw_verdict = meta.get("verdict") or meta.get("status")
    if raw_verdict:
        verdict = _normalize_verdict(raw_verdict)
    elif re.search(r"\b(VERDICT|STATUS)\s*[:=]\s*PASS\b", raw, re.IGNORECASE) or "[PASS]" in raw:
        verdict = "PASS"
    elif re.search(r"\b(VERDICT|STATUS)\s*[:=]\s*FAIL\b", raw, re.IGNORECASE) or "[FAIL]" in raw:
        verdict = "FAIL"
    elif re.search(r"\b(VERDICT|STATUS)\s*[:=]\s*ERROR\b", raw, re.IGNORECASE) or "[ERROR]" in raw:
        verdict = "ERROR"
    elif sig:
        verdict = "FAIL" if is_fail else "ERROR"
    else:
        verdict = "PASS" if prose or title else "INFO"

    rec_host = meta.get("host") or meta.get("gpu") or meta.get("hardware") or resolved_host
    repo = meta.get("repo") or meta.get("repository") or ""
    ts = _normalize_ts(meta.get("date") or meta.get("timestamp"), fallback_mtime=mtime)
    sess_id = meta.get("session_id") or meta.get("job_id") or p.stem
    goal = _compact_line(title or p.stem, 280)
    summary = _compact_line(" ".join(prose[:5]), 360) if prose else goal

    ep_id = _make_episode_id("colab_queue", sess_id, 1, p.name)
    return [
        scrub_episode_card(
            EpisodeCard(
                episode_id=ep_id,
                host=rec_host,
                agent="colab_queue",
                repo=repo,
                ts=ts,
                session_id=sess_id,
                turn_idx=1,
                goal=goal,
                files_touched=files,
                commands_run=cmds,
                verdict=verdict,
                error_sig=sig,
                summary=summary,
                token_bill={},
                source_ref=path_str,
            )
        )
    ]


# ---------------------------------------------------------------------------
# 5. Generic / Codex JSONL Fallback Parser
# ---------------------------------------------------------------------------


def parse_generic_jsonl(
    path: str | Path,
    *,
    host: str | None = None,
    agent: str | None = None,
) -> list[EpisodeCard]:
    """Fallback parser for `codex` and generic agent JSONL logs."""
    p = Path(path).expanduser()
    if not p.is_file():
        return []
    resolved_host = host or _default_host()
    mtime = p.stat().st_mtime
    path_str = str(p)
    low_path = path_str.lower()
    default_agent = _normalize_agent(
        agent or ("codex" if "codex" in low_path else "generic")
    )

    records: list[tuple[int, dict[str, Any]]] = []
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for lineno, raw_line in enumerate(fh, 1):
            s = raw_line.strip()
            if not s:
                continue
            try:
                d = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict):
                records.append((lineno, d))

    if not records:
        return []

    # Detect whether file is a multi-message chat/response stream vs 1-episode-per-line log
    has_roles = any(
        str((r.get("message") if isinstance(r.get("message"), dict) else r).get("role") or r.get("type") or "")
        in ("user", "assistant", "function_call", "function_call_output", "response_item")
        and "goal" not in r
        for _, r in records[:25]
    )

    if has_roles:
        session_id = p.stem
        repo = ""
        cards: list[EpisodeCard] = []
        cur: _TurnAccumulator | None = None
        turn_idx = 0

        for lineno, rec in records:
            if rec.get("session_id") or rec.get("id") and str(rec.get("type") or "") in ("session", "session_meta"):
                session_id = str(rec.get("session_id") or rec.get("id"))
            payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else rec
            if payload.get("cwd") and not repo:
                repo = str(payload["cwd"])

            msg = payload.get("message") if isinstance(payload.get("message"), dict) else payload
            rtype = str(payload.get("type") or rec.get("type") or "")
            role = str(msg.get("role") or rtype or "").strip()
            ts = _normalize_ts(rec.get("timestamp") or rec.get("ts") or payload.get("timestamp"), fallback_mtime=mtime)

            if role in ("system", "developer", "session_meta", "session"):
                continue

            if role == "user":
                goal = _compact_line(_extract_text_from_content(msg.get("content") or msg.get("text") or ""), 280)
                if not goal:
                    continue
                if cur is not None:
                    cards.append(cur.finalize())
                turn_idx += 1
                cur = _TurnAccumulator(
                    agent=default_agent,
                    host=resolved_host,
                    session_id=session_id,
                    repo=repo,
                    turn_idx=turn_idx,
                    ts=ts,
                    goal=goal,
                    start_line=lineno,
                    path_str=path_str,
                )
                continue

            if cur is None:
                continue
            cur.end_line = lineno
            _accumulate_usage(cur.token_bill, msg.get("usage") or rec.get("usage"))

            if role == "assistant" or rtype == "message":
                txt = _extract_text_from_content(msg.get("content") or msg.get("text") or "")
                if txt.strip():
                    cur.assistant_texts.append(txt)
                tcalls = msg.get("tool_calls")
                if isinstance(tcalls, list):
                    for tc in tcalls:
                        if isinstance(tc, dict):
                            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                            cur.had_action = True
                            _extract_tool_touch(
                                str(fn.get("name") or ""),
                                fn.get("arguments") or fn.get("input"),
                                cur.files,
                                cur.commands,
                            )
            elif rtype in ("function_call", "local_shell_call", "custom_tool_call"):
                cur.had_action = True
                _extract_tool_touch(
                    str(payload.get("name") or rtype),
                    payload.get("arguments") or payload.get("action") or payload,
                    cur.files,
                    cur.commands,
                )
            elif role == "tool" or rtype in ("function_call_output", "local_shell_call_output", "tool_result"):
                out_txt = _extract_text_from_content(
                    payload.get("output") or msg.get("content") or ""
                )
                exit_c = payload.get("exit_code") if isinstance(payload.get("exit_code"), int) else None
                is_err = bool(payload.get("is_error") or payload.get("error"))
                cur.record_tool_result(out_txt[:4000], is_error=is_err, exit_code=exit_c)

        if cur is not None:
            cards.append(cur.finalize())
        return cards

    # Event-per-line JSONL fallback
    out_cards: list[EpisodeCard] = []
    for idx, (lineno, rec) in enumerate(records, 1):
        rec_agent = _normalize_agent(str(rec.get("agent") or default_agent))
        sess_id = str(rec.get("session_id") or rec.get("conversationId") or rec.get("id") or p.stem)
        repo = str(rec.get("repo") or rec.get("cwd") or rec.get("workspace") or "")
        ts = _normalize_ts(rec.get("ts") or rec.get("timestamp"), fallback_mtime=mtime)
        t_idx = int(rec.get("turn_idx") or idx)
        raw_goal = str(
            rec.get("goal")
            or rec.get("prompt")
            or rec.get("query")
            or rec.get("task")
            or rec.get("display")
            or rec.get("message")
            or rec.get("cmd")
            or ""
        )
        goal = _compact_line(raw_goal, 280)
        summary_raw = str(rec.get("summary") or rec.get("response") or rec.get("output") or goal)
        if not goal and not summary_raw:
            continue
        if not goal:
            goal = _compact_line(summary_raw, 280)

        files: list[str] = []
        for fk in ("files_touched", "files", "paths"):
            if isinstance(rec.get(fk), list):
                files.extend(str(x) for x in rec[fk] if str(x).strip())
        if isinstance(rec.get("file"), str):
            files.append(rec["file"])

        cmds: list[str] = []
        for ck in ("commands_run", "commands"):
            if isinstance(rec.get(ck), list):
                cmds.extend(str(x) for x in rec[ck] if str(x).strip())
        if isinstance(rec.get("command"), str):
            cmds.append(rec["command"])

        err_raw = str(rec.get("error_sig") or rec.get("error") or rec.get("err") or "")
        sig, is_fail = _extract_error_sig(err_raw)
        if err_raw and not sig:
            sig = _compact_line(err_raw, 180)

        if rec.get("verdict") is not None or rec.get("status") is not None:
            verdict = _normalize_verdict(rec.get("verdict") if rec.get("verdict") is not None else rec.get("status"))
        elif isinstance(rec.get("ok"), bool):
            verdict = "PASS" if rec["ok"] else "FAIL"
        elif sig:
            verdict = "FAIL" if is_fail else "ERROR"
        else:
            verdict = "PASS" if (files or cmds or rec.get("response") or rec.get("summary")) else "INFO"

        bill: dict[str, int] = {}
        _accumulate_usage(bill, rec.get("token_bill") or rec.get("usage"))

        ep_id = str(rec.get("episode_id") or _make_episode_id(rec_agent, sess_id, t_idx, f"{p.name}:{lineno}"))
        out_cards.append(
            scrub_episode_card(
                EpisodeCard(
                    episode_id=ep_id,
                    host=str(rec.get("host") or resolved_host),
                    agent=rec_agent,
                    repo=repo,
                    ts=ts,
                    session_id=sess_id,
                    turn_idx=t_idx,
                    goal=goal,
                    files_touched=files,
                    commands_run=cmds,
                    verdict=verdict,
                    error_sig=sig,
                    summary=_compact_line(summary_raw, 360),
                    token_bill=bill,
                    source_ref=str(rec.get("source_ref") or f"{path_str}#L{lineno}"),
                )
            )
        )
    return out_cards


# ---------------------------------------------------------------------------
# Auto-Discovery & Parser Dispatch
# ---------------------------------------------------------------------------


def _parse_sources_arg(sources: str | Iterable[str] | None) -> set[str] | None:
    if sources is None:
        return None
    raw_items: list[str] = []
    if isinstance(sources, str):
        raw_items = [x.strip() for x in sources.split(",") if x.strip()]
    else:
        for item in sources:
            for sub in str(item).split(","):
                if sub.strip():
                    raw_items.append(sub.strip())
    if not raw_items:
        return set()
    return {_normalize_agent(x) for x in raw_items}


def _discover_home_files(allowed_sources: set[str]) -> list[tuple[str, Path]]:
    try:
        home = Path.home()
    except RuntimeError:
        return []

    found: list[tuple[str, Path]] = []
    if "pi" in allowed_sources:
        pi_dir = home / ".pi" / "agent" / "sessions"
        if pi_dir.is_dir():
            found.extend(("pi", p) for p in pi_dir.rglob("*.jsonl") if p.is_file())

    if "claude" in allowed_sources:
        cl_dir = home / ".claude" / "projects"
        if cl_dir.is_dir():
            found.extend(("claude", p) for p in cl_dir.rglob("*.jsonl") if p.is_file())

    if "agy" in allowed_sources:
        agy_dir = home / ".gemini" / "antigravity-cli"
        if agy_dir.is_dir():
            for p in agy_dir.rglob("*.jsonl"):
                if p.is_file():
                    found.append(("agy", p))

    if "codex" in allowed_sources:
        cx_dir = home / ".codex"
        if cx_dir.is_dir():
            for p in cx_dir.rglob("*.jsonl"):
                if p.is_file():
                    found.append(("codex", p))

    if "colab_queue" in allowed_sources:
        for cand_dir in (
            home / ".kvhawk" / "colab_queue" / "receipts",
            home / ".colab_queue" / "receipts",
            Path.cwd() / "receipts",
        ):
            if cand_dir.is_dir():
                for ext in ("*.json", "*.md"):
                    found.extend(("colab_queue", p) for p in cand_dir.rglob(ext) if p.is_file())

    return found


def _classify_extra_file(p: Path) -> str:
    s = str(p).replace("\\", "/").lower()
    suffix = p.suffix.lower()
    if suffix == ".md":
        return "colab_queue"
    if suffix == ".json":
        return "colab_queue"
    if "/.pi/" in s or "pi_session" in p.name.lower() or p.name.lower().startswith("pi_"):
        return "pi"
    if "/.claude/" in s or "claude" in p.name.lower():
        return "claude"
    if "antigravity" in s or "agy" in p.name.lower():
        return "agy"
    if "/.codex/" in s or "codex" in p.name.lower():
        return "codex"
    if "/receipts/" in s or "receipt" in p.name.lower():
        return "colab_queue"

    # Sniff first JSON line for exact schema signature
    try:
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for _ in range(5):
                ln = fh.readline()
                if not ln:
                    break
                ln = ln.strip()
                if not ln:
                    continue
                d = json.loads(ln)
                if not isinstance(d, dict):
                    continue
                if d.get("type") == "session" and "cwd" in d and "version" in d:
                    return "pi"
                if "sessionId" in d and ("userType" in d or d.get("type") in ("mode", "permission-mode", "file-history-snapshot", "user", "assistant")):
                    return "claude"
                if "conversationId" in d and "display" in d:
                    return "agy"
                break
    except Exception:
        pass
    return "generic"


def _dispatch_parse(source_kind: str, p: Path, *, host: str | None = None) -> list[EpisodeCard]:
    if source_kind == "pi":
        return parse_pi_session_jsonl(p, host=host)
    if source_kind == "claude":
        return parse_claude_session_jsonl(p, host=host)
    if source_kind == "agy":
        return parse_agy_history_jsonl(p, host=host)
    if source_kind == "colab_queue":
        return parse_colab_receipt(p, host=host)
    if source_kind == "codex":
        return parse_generic_jsonl(p, host=host, agent="codex")
    return parse_generic_jsonl(p, host=host, agent="generic")


def _atomic_write_json(target: Path, payload: Any) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _load_existing_episodes(episodes_path: Path) -> dict[str, dict[str, Any]]:
    ordered: dict[str, dict[str, Any]] = {}
    if not episodes_path.is_file():
        return ordered
    with episodes_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                d = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict) and d.get("episode_id"):
                ordered[str(d["episode_id"])] = d
    return ordered


def _compute_store_stats(
    store: Path,
    episodes_map: dict[str, dict[str, Any]],
    watermarks: dict[str, dict[str, Any]],
    *,
    last_raw_bytes_scanned: int = 0,
    last_distilled_bytes_written: int = 0,
) -> dict[str, Any]:
    by_agent: dict[str, int] = {}
    by_verdict: dict[str, int] = {}
    by_host: dict[str, int] = {}
    by_repo: dict[str, int] = {}

    for ep in episodes_map.values():
        ag = str(ep.get("agent") or "generic")
        vd = str(ep.get("verdict") or "INFO")
        hs = str(ep.get("host") or "localhost")
        rp = str(ep.get("repo") or "")
        by_agent[ag] = by_agent.get(ag, 0) + 1
        by_verdict[vd] = by_verdict.get(vd, 0) + 1
        by_host[hs] = by_host.get(hs, 0) + 1
        if rp:
            by_repo[rp] = by_repo.get(rp, 0) + 1

    ep_path = store / "episodes.jsonl"
    distilled_bytes = ep_path.stat().st_size if ep_path.is_file() else 0
    total_raw_bytes = sum(int(w.get("size_bytes") or 0) for w in watermarks.values() if isinstance(w, dict))
    ratio = round(total_raw_bytes / max(1, distilled_bytes), 2) if (total_raw_bytes > 0 and distilled_bytes > 0) else 0.0
    pct_saved = (
        round(max(0.0, (1.0 - (distilled_bytes / total_raw_bytes)) * 100.0), 1)
        if total_raw_bytes > 0
        else 0.0
    )

    return {
        "store_dir": str(store),
        "total_episodes": len(episodes_map),
        "by_agent": dict(sorted(by_agent.items())),
        "by_verdict": dict(sorted(by_verdict.items())),
        "by_host": dict(sorted(by_host.items())),
        "by_repo": dict(sorted(by_repo.items())),
        "raw_bytes": total_raw_bytes,
        "total_raw_bytes": total_raw_bytes,
        "distilled_bytes": distilled_bytes,
        "total_distilled_bytes": distilled_bytes,
        "last_raw_bytes_scanned": int(last_raw_bytes_scanned),
        "last_distilled_bytes_written": int(last_distilled_bytes_written),
        "compression_ratio": ratio,
        "compression_pct_saved": pct_saved,
        "watermark_count": len(watermarks),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Incremental Ingestion Entry Point
# ---------------------------------------------------------------------------


def ingest_agent_logs(
    out_dir: str | Path | None = None,
    sources: str | Iterable[str] | None = None,
    extra_paths: Iterable[str | Path] | None = None,
    limit_files: int = 200,
    *,
    host: str | None = None,
) -> dict[str, Any]:
    """Incrementally ingest and distill agent logs into `episodes.jsonl` + markdown cards."""
    t0 = time.perf_counter()
    store = Path(out_dir).expanduser().resolve() if out_dir is not None else default_agent_logs_dir().resolve()
    store.mkdir(parents=True, exist_ok=True)
    cards_root = store / "cards"
    cards_root.mkdir(parents=True, exist_ok=True)

    wm_path = store / "watermarks.json"
    ep_path = store / "episodes.jsonl"
    st_path = store / "stats.json"

    watermarks: dict[str, dict[str, Any]] = {}
    if wm_path.is_file():
        try:
            loaded_wm = json.loads(wm_path.read_text(encoding="utf-8"))
            if isinstance(loaded_wm, dict):
                raw_files = loaded_wm.get("files") if isinstance(loaded_wm.get("files"), dict) else loaded_wm
                for k, v in raw_files.items():
                    if isinstance(v, dict):
                        watermarks[str(k)] = v
        except Exception:
            watermarks = {}

    parsed_sources = _parse_sources_arg(sources)
    extra_list = [Path(p).expanduser() for p in (extra_paths or ()) if str(p).strip()]

    candidates: list[tuple[str, Path]] = []
    # Auto-discover from Path.home() when no extra_paths were isolated OR when sources were explicitly requested.
    if not extra_list or parsed_sources is not None:
        active_sources = (
            parsed_sources
            if parsed_sources is not None
            else {"pi", "claude", "agy", "codex", "colab_queue"}
        )
        if active_sources:
            candidates.extend(_discover_home_files(active_sources))

    for ep in extra_list:
        if ep.is_file():
            kind = _classify_extra_file(ep)
            if parsed_sources is None or not parsed_sources or kind in parsed_sources:
                candidates.append((kind, ep))
        elif ep.is_dir():
            for child in ep.rglob("*"):
                if not child.is_file():
                    continue
                if child.suffix.lower() not in (".jsonl", ".json", ".md"):
                    continue
                # Never self-ingest an agent_logs output store
                if child.name in ("episodes.jsonl", "watermarks.json", "stats.json") or "cards" in child.parts:
                    if (child.parent / "watermarks.json").is_file() or (child.parent.parent / "episodes.jsonl").is_file():
                        continue
                kind = _classify_extra_file(child)
                if parsed_sources is None or not parsed_sources or kind in parsed_sources:
                    candidates.append((kind, child))

    # Deduplicate candidate paths & sort by mtime descending so newest sessions are prioritized
    dedup_cands: dict[str, tuple[str, Path, os.stat_result]] = {}
    for kind, p in candidates:
        try:
            rp = p.resolve()
            if rp == ep_path or rp == wm_path or rp == st_path or cards_root in rp.parents:
                continue
            st = rp.stat()
        except OSError:
            continue
        key = str(rp)
        if key not in dedup_cands:
            dedup_cands[key] = (kind, rp, st)

    ordered_cands = sorted(
        dedup_cands.values(),
        key=lambda item: (-item[2].st_mtime_ns, str(item[1])),
    )

    episodes_map = _load_existing_episodes(ep_path)
    max_f = max(0, int(limit_files))
    files_processed = 0
    files_skipped_watermark = 0
    raw_bytes_scanned = 0
    new_lines_to_append: list[str] = []
    needs_full_rewrite = False
    episodes_added = 0
    episodes_updated = 0

    for kind, rp, st in ordered_cands:
        p_key = str(rp)
        wm_key = f"{p_key}|{st.st_mtime_ns}|{st.st_size}"
        prev = watermarks.get(p_key)
        if (
            isinstance(prev, dict)
            and prev.get("watermark_key") == wm_key
            and int(prev.get("mtime_ns", -1)) == st.st_mtime_ns
            and int(prev.get("size_bytes", -1)) == st.st_size
        ):
            files_skipped_watermark += 1
            continue

        if files_processed >= max_f:
            break

        cards = _dispatch_parse(kind, rp, host=host)
        files_processed += 1
        raw_bytes_scanned += int(st.st_size)

        card_ids: list[str] = []
        for raw_card in cards:
            card = scrub_episode_card(raw_card)
            cdict = card.to_dict()
            eid = card.episode_id
            card_ids.append(eid)

            prev_ep = episodes_map.get(eid)
            if prev_ep is None:
                episodes_map[eid] = cdict
                new_lines_to_append.append(json.dumps(cdict, ensure_ascii=False) + "\n")
                episodes_added += 1
            elif prev_ep != cdict:
                episodes_map[eid] = cdict
                needs_full_rewrite = True
                episodes_updated += 1
            else:
                continue

            md_path = cards_root / card.agent / f"{eid}.md"
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(card.to_markdown(), encoding="utf-8")

        watermarks[p_key] = {
            "path": p_key,
            "source": kind,
            "mtime_ns": int(st.st_mtime_ns),
            "size_bytes": int(st.st_size),
            "watermark_key": wm_key,
            "episodes": len(card_ids),
            "ingested_at": datetime.now(timezone.utc).isoformat(),
        }

    distilled_bytes_written = 0
    if needs_full_rewrite:
        payload_lines = [json.dumps(ep, ensure_ascii=False) + "\n" for ep in episodes_map.values()]
        blob = "".join(payload_lines)
        distilled_bytes_written = len(blob.encode("utf-8"))
        fd, tmp_ep = tempfile.mkstemp(prefix=".episodes.jsonl.", suffix=".tmp", dir=str(store))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(blob)
            os.replace(tmp_ep, ep_path)
        except BaseException:
            try:
                os.unlink(tmp_ep)
            except OSError:
                pass
            raise
    elif new_lines_to_append:
        append_blob = "".join(new_lines_to_append)
        distilled_bytes_written = len(append_blob.encode("utf-8"))
        with ep_path.open("a", encoding="utf-8") as fh:
            fh.write(append_blob)
    elif not ep_path.exists():
        ep_path.write_text("", encoding="utf-8")

    _atomic_write_json(wm_path, {"version": 1, "files": watermarks})
    stats = _compute_store_stats(
        store,
        episodes_map,
        watermarks,
        last_raw_bytes_scanned=raw_bytes_scanned,
        last_distilled_bytes_written=distilled_bytes_written,
    )
    _atomic_write_json(st_path, stats)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": True,
        "store_dir": str(store),
        "episodes_path": str(ep_path),
        "cards_dir": str(cards_root),
        "files_discovered": len(ordered_cands),
        "files_processed": files_processed,
        "files_skipped_watermark": files_skipped_watermark,
        "episodes_added": episodes_added,
        "episodes_updated": episodes_updated,
        "total_episodes": stats["total_episodes"],
        "raw_bytes_scanned": raw_bytes_scanned,
        "distilled_bytes_written": distilled_bytes_written,
        "total_raw_bytes": stats["total_raw_bytes"],
        "total_distilled_bytes": stats["total_distilled_bytes"],
        "compression_ratio": stats["compression_ratio"],
        "compression_pct_saved": stats["compression_pct_saved"],
        "watermark_count": stats["watermark_count"],
        "by_agent": stats["by_agent"],
        "by_verdict": stats["by_verdict"],
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# Fast Weighted BM25 Search & Status
# ---------------------------------------------------------------------------

_RAW_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_INLINE_FILTER_RE = re.compile(r"\b(agent|verdict|host|repo):([^\s]+)", re.IGNORECASE)

_FIELD_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("error_sig", 4.0),
    ("goal", 3.0),
    ("files", 3.0),
    ("commands", 2.5),
    ("summary", 2.0),
    ("meta", 1.5),
)


_SYNTHETIC_STOP_SUBTOKENS: frozenset[str] = frozenset({
    "error",
    "exception",
    "failure",
    "err",
    "py",
    "ts",
    "js",
    "rs",
    "md",
    "json",
    "jsonl",
    "src",
    "test",
    "tests",
})


def _tokenize_search(text: str, *, is_query: bool = False) -> list[str]:
    if not text:
        return []
    tokens: list[str] = []
    for m in _RAW_TOKEN_RE.finditer(text):
        raw = m.group(0).strip(".:/-_")
        if not raw:
            continue
        low = raw.lower()
        tokens.append(low)
        # Also index sub-segments across path/snake/camel boundaries for high recall
        parts = re.split(r"[./:_-]+", raw)
        if len(parts) > 1:
            for pt in parts:
                if len(pt) >= 2:
                    pt_low = pt.lower()
                    if pt_low != low and (not is_query or pt_low not in _SYNTHETIC_STOP_SUBTOKENS):
                        tokens.append(pt_low)
                    for sub in _CAMEL_SPLIT_RE.split(pt):
                        sub_low = sub.lower()
                        if len(sub) >= 2 and sub_low != pt_low and (not is_query or sub_low not in _SYNTHETIC_STOP_SUBTOKENS):
                            tokens.append(sub_low)
        else:
            camel = _CAMEL_SPLIT_RE.split(raw)
            if len(camel) > 1:
                for sub in camel:
                    sub_low = sub.lower()
                    if len(sub) >= 2 and (not is_query or sub_low not in _SYNTHETIC_STOP_SUBTOKENS):
                        tokens.append(sub_low)
    return tokens


def _repo_matches(card_repo: str, filter_repo: str) -> bool:
    if not filter_repo:
        return True
    cr = card_repo.replace("\\", "/").rstrip("/").lower()
    fr = filter_repo.replace("\\", "/").rstrip("/").lower()
    if cr == fr or cr.endswith("/" + fr):
        return True
    return fr in cr


def search_episode_logs(
    query: str,
    store_dir: str | Path | None = None,
    *,
    agent: str | None = None,
    verdict: str | None = None,
    host: str | None = None,
    repo: str | None = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """Weighted BM25 + exact-signature search over distilled `episodes.jsonl`."""
    t0 = time.perf_counter()
    store = Path(store_dir).expanduser().resolve() if store_dir is not None else default_agent_logs_dir().resolve()
    ep_path = store / "episodes.jsonl"
    st_path = store / "stats.json"

    # Extract optional inline filters (`agent:pi`, `verdict:FAIL`, `host:x1`, `repo:kvhawk`)
    q_clean = str(query or "")
    eff_agent = agent
    eff_verdict = verdict
    eff_host = host
    eff_repo = repo
    if _INLINE_FILTER_RE.search(q_clean):
        def _consume_filter(m: re.Match[str]) -> str:
            nonlocal eff_agent, eff_verdict, eff_host, eff_repo
            fk = m.group(1).lower()
            fv = m.group(2)
            if fk == "agent" and eff_agent is None:
                eff_agent = fv
                return " "
            if fk == "verdict" and eff_verdict is None:
                eff_verdict = fv
                return " "
            if fk == "host" and eff_host is None:
                eff_host = fv
                return " "
            if fk == "repo" and eff_repo is None:
                eff_repo = fv
                return " "
            return m.group(0)

        q_clean = _INLINE_FILTER_RE.sub(_consume_filter, q_clean).strip()

    norm_agent = _normalize_agent(eff_agent) if eff_agent else None
    norm_verdict = _normalize_verdict(eff_verdict) if eff_verdict else None
    norm_host = eff_host.strip().lower() if eff_host else None
    norm_repo = eff_repo.strip() if eff_repo else None

    stats_meta: dict[str, Any] = {}
    if st_path.is_file():
        try:
            stats_meta = json.loads(st_path.read_text(encoding="utf-8"))
        except Exception:
            stats_meta = {}

    cards: list[EpisodeCard] = []
    if ep_path.is_file():
        with ep_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    d = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(d, dict):
                    cards.append(EpisodeCard.from_dict(d))

    total_episodes = len(cards)
    filtered: list[EpisodeCard] = []
    for c in cards:
        if norm_agent and c.agent != norm_agent:
            continue
        if norm_verdict and c.verdict != norm_verdict:
            continue
        if norm_host and c.host.lower() != norm_host and norm_host not in c.host.lower():
            continue
        if norm_repo and not _repo_matches(c.repo, norm_repo):
            continue
        filtered.append(c)

    k = max(1, int(top_k))
    q_stripped = q_clean.strip()
    q_terms = [] if q_stripped in ("", "*") else _tokenize_search(q_stripped, is_query=True)

    hits: list[dict[str, Any]] = []
    if not q_terms:
        # Filter-only browse: return most recent episodes first
        recent = sorted(filtered, key=lambda c: (c.ts, c.turn_idx), reverse=True)[:k]
        for rank, c in enumerate(recent, 1):
            hd = c.to_dict()
            hd["rank"] = rank
            hd["score"] = 1.0
            hits.append(hd)
    elif filtered:
        # Build weighted term-frequency vectors & document frequencies for BM25
        k1 = 1.5
        b = 0.75
        n_docs = len(filtered)
        unique_q = list(dict.fromkeys(q_terms))
        q_set = set(unique_q)
        df: dict[str, int] = {qt: 0 for qt in unique_q}
        doc_tf: list[dict[str, float]] = []
        doc_lens: list[float] = []
        doc_blobs: list[tuple[str, str, str]] = []

        for c in filtered:
            fields_map = {
                "error_sig": c.error_sig,
                "goal": c.goal,
                "files": " ".join(c.files_touched),
                "commands": " ".join(c.commands_run),
                "summary": c.summary,
                "meta": f"{c.agent} {c.verdict} {c.host} {c.repo} {c.session_id} {c.episode_id}",
            }
            tf: dict[str, float] = {}
            w_len = 0.0
            for fname, weight in _FIELD_WEIGHTS:
                ftoks = _tokenize_search(fields_map[fname])
                w_len += len(ftoks) * weight
                for tok in ftoks:
                    if tok in q_set:
                        tf[tok] = tf.get(tok, 0.0) + weight
            for qt in tf:
                df[qt] = df.get(qt, 0) + 1
            doc_tf.append(tf)
            doc_lens.append(max(1.0, w_len))
            doc_blobs.append(
                (
                    c.error_sig.lower(),
                    f"{c.goal} {' '.join(c.files_touched)} {' '.join(c.commands_run)}".lower(),
                    c.summary.lower(),
                )
            )

        avg_dl = sum(doc_lens) / max(1, n_docs)
        q_low = q_stripped.lower()
        scored: list[tuple[float, str, EpisodeCard]] = []

        for idx, c in enumerate(filtered):
            tf = doc_tf[idx]
            if not tf and q_low not in doc_blobs[idx][0] and q_low not in doc_blobs[idx][1] and q_low not in doc_blobs[idx][2]:
                continue
            dl = doc_lens[idx]
            score = 0.0
            for qt in unique_q:
                f_val = tf.get(qt, 0.0)
                if f_val <= 0.0:
                    continue
                n_qt = df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - n_qt + 0.5) / (n_qt + 0.5))
                denom = f_val + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
                score += idf * ((f_val * (k1 + 1.0)) / max(1e-9, denom))

            # Exact phrase / error-signature / filename boost
            err_b, act_b, sum_b = doc_blobs[idx]
            if len(q_low) >= 3:
                if q_low in err_b:
                    score += 4.0
                if q_low in act_b:
                    score += 2.5
                elif q_low in sum_b:
                    score += 1.2

            if score > 0.0:
                scored.append((score, c.ts, c))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for rank, (sc, _ts, c) in enumerate(scored[:k], 1):
            hd = c.to_dict()
            hd["rank"] = rank
            hd["score"] = round(sc, 4)
            hits.append(hd)

    distilled_bytes = int(stats_meta.get("total_distilled_bytes") or (ep_path.stat().st_size if ep_path.is_file() else 0))
    raw_bytes = int(stats_meta.get("total_raw_bytes") or 0)
    comp_ratio = (
        float(stats_meta["compression_ratio"])
        if "compression_ratio" in stats_meta
        else (round(raw_bytes / max(1, distilled_bytes), 2) if (raw_bytes > 0 and distilled_bytes > 0) else 0.0)
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "ok": True,
        "query": query,
        "store_dir": str(store),
        "filters": {
            "agent": norm_agent,
            "verdict": norm_verdict,
            "host": eff_host,
            "repo": norm_repo,
        },
        "total_episodes": total_episodes,
        "filtered_episodes": len(filtered),
        "hits": hits,
        "total_raw_bytes": raw_bytes,
        "total_distilled_bytes": distilled_bytes,
        "compression_ratio": comp_ratio,
        "elapsed_ms": elapsed_ms,
    }


def agent_logs_status(store_dir: str | Path | None = None) -> dict[str, Any]:
    """Return episode counts by agent/verdict/host, raw vs distilled bytes, compression ratio, and watermarks."""
    store = Path(store_dir).expanduser().resolve() if store_dir is not None else default_agent_logs_dir().resolve()
    ep_path = store / "episodes.jsonl"
    wm_path = store / "watermarks.json"
    st_path = store / "stats.json"

    watermarks: dict[str, dict[str, Any]] = {}
    if wm_path.is_file():
        try:
            loaded_wm = json.loads(wm_path.read_text(encoding="utf-8"))
            if isinstance(loaded_wm, dict):
                raw_files = loaded_wm.get("files") if isinstance(loaded_wm.get("files"), dict) else loaded_wm
                for k, v in raw_files.items():
                    if isinstance(v, dict):
                        watermarks[str(k)] = v
        except Exception:
            watermarks = {}

    episodes_map = _load_existing_episodes(ep_path)
    stats = _compute_store_stats(store, episodes_map, watermarks)
    if st_path.is_file():
        try:
            saved = json.loads(st_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                stats["last_raw_bytes_scanned"] = int(saved.get("last_raw_bytes_scanned", 0))
                stats["last_distilled_bytes_written"] = int(saved.get("last_distilled_bytes_written", 0))
        except Exception:
            pass
    stats["ok"] = True
    stats["exists"] = ep_path.is_file()
    return stats
