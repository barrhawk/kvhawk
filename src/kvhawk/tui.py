"""KVHawk terminal UI: Hermes/Rook-style help, `--skipcutscene` diagnostics, and a 3-step walkthrough.

Pure stdlib (zero PyTorch, zero new dependencies). Heavy modules (`ops`, `up_gateway`, `ast_chunker`,
`agent_kits`) are imported lazily so `import kvhawk.tui` stays fast. Color is disabled automatically when
`NO_COLOR` is set, `TERM=dumb`, or the target stream is not a TTY. Nothing here blocks on input unless an
interactive TTY (or an injected `input_fn`) is explicitly present.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, TextIO

__all__ = [
    "PERSONAS",
    "PERSONA_CHEATSHEETS",
    "render_fancy_help",
    "run_live_smoke_diagnostic",
    "run_skipcutscene",
    "run_walkthrough",
]

TAGLINE = "Pre-compiled AST block & superfact memory for Cloud CLIs & Local AIs"
GITHUB_REPO = "barrhawk/kvhawk"
GITHUB_URL = f"https://github.com/{GITHUB_REPO}"
TIP_LINE = (
    "Tip: run 'kvhawk' for the guided walkthrough · 'kvhawk --skipcutscene' to jump straight to "
    "diagnostics · '<cmd> -h' for subcommand flags"
)
TEASER = (
    "Next up: Plato's Light pretrained 3-bit `.kvlight` spokes (`0.536ms @ 32K`) + native self-editing "
    "KV-ISA models + Hawk-InfiniB."
)
DAILY_CMDS = (
    ("kvhawk brief", "repo orientation in one shot"),
    ("kvhawk handoff", "pack session state for the next agent"),
    ("kvhawk impact", "blast radius of a symbol/diff"),
    ("kvhawk test", "run only the tests that matter"),
)

PERSONA_ORDER = ("coding_agents", "local_llm", "kv_research")
_PERSONA_KEYS = {"1": "coding_agents", "2": "local_llm", "3": "kv_research"}
PERSONAS: dict[str, tuple[str, str]] = {
    "coding_agents": (
        "Coding Agents (0 GPU)",
        "Claude Code, Cursor, Codex, agy, Hermes — AST brief, impact & handoff",
    ),
    "local_llm": (
        "Local LLM Builder",
        "Ollama, llama.cpp, LM Studio — <350-tok prompt, ONNX + HTTP gateway",
    ),
    "kv_research": (
        "KV-Native / Research",
        "3-bit .kvimage / .kvlight, Triton mount, CoW fork & skeptic auditor",
    ),
}
_PERSONA_ALIASES: dict[str, str] = {
    "1": "coding_agents",
    "coding": "coding_agents",
    "coding-agents": "coding_agents",
    "coding_agents": "coding_agents",
    "2": "local_llm",
    "local": "local_llm",
    "local-llm": "local_llm",
    "local_llm": "local_llm",
    "local_llm_builder": "local_llm",
    "3": "kv_research",
    "kv": "kv_research",
    "kv-native": "kv_research",
    "kv_native": "kv_research",
    "kv_research": "kv_research",
    "research": "kv_research",
}
PERSONA_CHEATSHEETS: dict[str, tuple[tuple[str, str], ...]] = {
    "coding_agents": (
        ('kvhawk brief "fix auth"', "compact AST packet + measured token savings"),
        ("kvhawk handoff --to codex", "signed cross-agent handoff (.kvlayer)"),
        ("kvhawk test --base HEAD --run", "run only tests affected by your diff"),
    ),
    "local_llm": (
        ("kvhawk prompt --local", "<350-tok system prompt for Ollama / llama.cpp"),
        ("kvhawk up .", "local OpenAI gateway (:8742) + MCP server"),
        ('kvhawk brief "entry points"', "retrieve exact AST blocks for small context"),
    ),
    "kv_research": (
        ("kvhawk demo --gpu", "live 3-bit .kvimage TTFT & CoW fork receipt"),
        ("kvhawk build . -t repo:v1", "compile portable SHA-256 verified .kvimage"),
        ("python3 scripts/audit_platos_light_receipts.py", "verify 9,100 Plato's Light receipts"),
    ),
}

TIERS: dict[str, tuple[str, str]] = {
    "small": ("SMALL", "bge-small INT8 (33.1 MiB / ~33 MB)"),
    "big": ("BIG", "bge-small + ms-marco-MiniLM INT8 (~56 MB) + local gateway"),
    "offline": ("OFFLINE", "0 MB AST+lexical"),
}
_TIER_ORDER = ("small", "big", "offline")
_TIER_KEYS = {"1": "small", "2": "big", "0": "offline"}
_ACTION_ORDER = ("auto", "prompt", "none")
_ACTION_KEYS = {"a": "auto", "p": "prompt", "n": "none"}
_BIG_RERANKER_REPO = "Xenova/ms-marco-MiniLM-L-6-v2"

# id, display name, executables, config dirs (relative to $HOME)
_CLIENT_TABLE: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("claude", "Claude Code", ("claude",), (".claude",)),
    ("cursor", "Cursor", ("cursor",), (".cursor",)),
    ("antigravity", "Antigravity", ("agy", "antigravity"), (".gemini/antigravity", ".gemini/antigravity-cli")),
    ("hermes", "Hermes", ("hermes",), (".hermes",)),
    ("codex", "Codex", ("codex",), (".codex",)),
    ("windsurf", "Windsurf", ("windsurf",), (".codeium/windsurf",)),
    ("ollama", "Ollama", ("ollama",), (".ollama",)),
)
_MCP_WIRE_IDS = ("claude", "cursor", "antigravity")  # ids supported by ops.MCP_CLIENT_RELATIVE_PATHS


# --------------------------------------------------------------------------------------
# Palette & text primitives
# --------------------------------------------------------------------------------------
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


_UNICODE_PROBE = "╭─╮│╰╯✓▸●★◆…—–↑↓←"
_ASCII_MAP = {
    "╭": "+", "╮": "+", "╰": "+", "╯": "+", "─": "-", "│": "|", "✓": "[ok]", "✗": "[x]",
    "·": "|", "▸": ">", "●": "*", "○": "o", "★": "*", "◆": "*", "…": "...", "—": "--",
    "–": "-", "↑": "^", "↓": "v", "←": "<-", "→": "->", "█": "#", "░": ".", "▒": ":",
}


def _stream_encoding(stream: Any) -> str:
    return getattr(stream, "encoding", None) or "ascii"


def _supports_unicode(stream: Any = None) -> bool:
    stream = stream or sys.stdout
    try:
        _UNICODE_PROBE.encode(_stream_encoding(stream))
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def _encode_safe(text: str, stream: Any = None) -> str:
    """Return text that can never raise UnicodeEncodeError on ``stream``."""
    stream = stream or sys.stdout
    if _supports_unicode(stream):
        return text
    text = "".join(_ASCII_MAP.get(c, c) for c in text)
    enc = _stream_encoding(stream)
    try:
        return text.encode(enc, "replace").decode(enc, "replace")
    except LookupError:
        return text.encode("ascii", "replace").decode("ascii")


class _SafeStream:
    def __init__(self, stream: Any) -> None:
        self._s = stream

    def write(self, text: str) -> int:
        return self._s.write(_encode_safe(text, self._s))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._s, name)


def _safe_stream(stream: Any) -> Any:
    return stream if _supports_unicode(stream) else _SafeStream(stream)


def _use_color(stream: TextIO | None = None) -> bool:
    """Color policy: off for NO_COLOR, TERM=dumb, or non-TTY streams."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "") == "dumb":
        return False
    s = stream if stream is not None else sys.stdout
    try:
        return bool(s.isatty())
    except Exception:
        return False


class _Pal:
    """ANSI palette; every method is the identity function when `on` is False."""

    def __init__(self, on: bool) -> None:
        self.on = bool(on)
        if self.on and os.name == "nt":  # enable VT processing on modern Windows consoles
            try:
                os.system("")
            except Exception:
                pass

    def _w(self, code: str, s: str) -> str:
        return f"\x1b[{code}m{s}\x1b[0m" if self.on and s else s

    def accent(self, s: str) -> str:
        return self._w("38;5;80", s)

    def cyan(self, s: str) -> str:
        return self._w("38;5;51", s)

    def dim(self, s: str) -> str:
        return self._w("38;5;244", s)

    def border(self, s: str) -> str:
        return self._w("38;5;238", s)

    def bold(self, s: str) -> str:
        return self._w("1", s)

    def hi(self, s: str) -> str:
        return self._w("1;38;5;87", s)

    def green(self, s: str) -> str:
        return self._w("38;5;78", s)

    def amber(self, s: str) -> str:
        return self._w("38;5;214", s)

    def red(self, s: str) -> str:
        return self._w("38;5;203", s)

    def pill(self, text: str, level: str) -> str:
        """Status pill: level in ok / warn / bad / off."""
        glyph = {"ok": "✓", "warn": "!", "bad": "✗", "off": "·"}.get(level, "·")
        label = f"{glyph} {text}"
        if not self.on:
            return f"[{label}]"
        bg = {"ok": "48;5;78", "warn": "48;5;214", "bad": "48;5;203", "off": "48;5;238"}.get(level, "48;5;238")
        fg = "38;5;16" if level != "off" else "38;5;250"
        return f"\x1b[{bg};{fg}m {label} \x1b[0m"


def _vlen(s: str) -> int:
    return len(_ANSI_RE.sub("", s))


def _pad(s: str, w: int) -> str:
    return s + " " * max(0, w - _vlen(s))


def _clip(s: str, w: int) -> str:
    """Clip to `w` visible cells, preserving ANSI escapes."""
    if _vlen(s) <= w:
        return s
    out: list[str] = []
    vis = 0
    i = 0
    while i < len(s) and vis < max(0, w - 1):
        m = _ANSI_RE.match(s, i)
        if m:
            out.append(m.group(0))
            i = m.end()
            continue
        out.append(s[i])
        vis += 1
        i += 1
    clipped = "".join(out)
    return clipped + ("…\x1b[0m" if "\x1b" in clipped else "…")


def _wrap(text: str, width: int, indent: str = "", hang: str = "") -> list[str]:
    import textwrap

    return textwrap.wrap(text, width=max(8, width), initial_indent=indent, subsequent_indent=hang) or [indent]


def _term_width(stream: TextIO | None = None, lo: int = 64, hi: int = 100) -> int:
    try:
        cols = shutil.get_terminal_size((90, 24)).columns
    except Exception:
        cols = 90
    return max(lo, min(hi, cols))


def _box(lines: list[str], width: int, pal: _Pal, title: str = "", footer: str = "") -> list[str]:
    """Rounded box (`╭─╮│╰╯`) with optional title/footer embedded in the top/bottom rule."""
    inner = width - 4
    b = pal.border

    def rule(left: str, right: str, label: str) -> str:
        if label:
            lab = f" {label} "
            fill = max(0, width - 2 - 1 - _vlen(lab))
            return b(left + "─") + lab + b("─" * fill + right)
        return b(left + "─" * (width - 2) + right)

    out = [rule("╭", "╮", title)]
    for ln in lines:
        out.append(b("│") + " " + _pad(_clip(ln, inner), inner) + " " + b("│"))
    out.append(rule("╰", "╯", footer))
    return out


def _columns(left: list[str], right: list[str], lw: int, rw: int, gap: str = "  ") -> list[str]:
    n = max(len(left), len(right))
    left = left + [""] * (n - len(left))
    right = right + [""] * (n - len(right))
    return [_pad(_clip(a, lw), lw) + gap + _clip(b, rw) for a, b in zip(left, right)]


def _version(version: str | None = None) -> str:
    if version:
        return str(version)
    try:
        from . import __version__

        return str(__version__)
    except Exception:
        return "unknown"


def _normalize_persona(raw: Any) -> str | None:
    if raw is None:
        return None
    key = str(raw).strip().lower()
    if not key:
        return None
    return _PERSONA_ALIASES.get(key)


def _kvhawk_home_dir() -> Path:
    env_home = os.environ.get("KVHAWK_HOME")
    if env_home:
        return Path(env_home).expanduser()
    try:
        return Path.home() / ".kvhawk"
    except RuntimeError:
        import tempfile

        return Path(tempfile.gettempdir()) / ".kvhawk"


def _config_path() -> Path:
    return _kvhawk_home_dir() / "config.json"


def _load_tui_config() -> dict[str, Any]:
    p = _config_path()
    try:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _save_tui_config(updates: dict[str, Any]) -> None:
    p = _config_path()
    try:
        import tempfile

        cur = _load_tui_config()
        cur.update(updates)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(cur, fh, indent=2, sort_keys=True)
                fh.write("\n")
            os.replace(tmp, p)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except Exception:
        pass


# --------------------------------------------------------------------------------------
# 1. Fancy help
# --------------------------------------------------------------------------------------
def _help_sections(prog: str) -> list[tuple[str, list[tuple[str, str]]]]:
    p = prog
    return [
        (
            "Quickstart & Walkthrough",
            [
                (p, "interactive TUI walkthrough (persona, model, wiring, proof)"),
                (f"{p} --skipcutscene", "fast diagnostics + setup, zero prompts"),
                (f"{p} setup", "guided setup: model tier, MCP, agent skills"),
                (f"{p} doctor", "check ONNX, Tree-sitter, UDS, image store"),
                (f"{p} demo", "end-to-end demo on a sample repo"),
            ],
        ),
        (
            "Daily Driver (Cloud + Local AI)",
            [
                (f"{p} brief", "repo orientation: layout, hot symbols, entry points"),
                (f"{p} search", "hybrid AST + semantic code search"),
                (f"{p} graph", "call / import graph around a symbol"),
                (f"{p} impact", "blast radius of a symbol or diff"),
                (f"{p} test", "select only the tests affected by a change"),
                (f"{p} handoff", "pack session state into a .kvlayer"),
                (f"{p} pickup", "resume another agent's handoff"),
                (f"{p} remember", "save a durable project fact"),
                (f"{p} recall", "query saved facts"),
                (f"{p} stats", "index size, hit rates, token savings"),
                (f"{p} scope", "offline HTML map of the repo"),
                (f"{p} bench", "token-savings benchmark on your repo"),
                (f"{p} check", "pre-push guard: secrets + critical .kvnot"),
                (f"{p} relay", "quota relay: hand off to another agent"),
                (f"{p} calibrate", "measure repo fit: GO / CONDITIONAL / NO-GO verdict"),
                (f"{p} watch", "live tab debug stream of dogfood.jsonl"),
                (f"{p} logs", "ingest & search distilled AI agent episode logs"),
                (f"{p} update", "check for updates & view What's New release notes"),
                (f"{p} feedback", "sanitized bug/feedback preview + GitHub issue link"),
            ],
        ),
        (
            "Agent Skills, Prompts & MCP",
            [
                (f"{p} init", "write MCP config for Claude / Cursor / Antigravity"),
                (f"{p} install-skills", "install SKILL.md + system instructions"),
                (f"{p} prompt", "print a setup prompt to hand to your AI agent"),
                (f"{p} up", "start the local gateway (OpenAI-compatible)"),
                (f"{p} run", "serve the MCP tools for a project"),
                (f"{p} daemon", "background UDS daemon for instant lookups"),
                (f"{p} ollama wrap", "Modelfile wrapping a base model with KVHawk"),
            ],
        ),
        (
            "Portable Memory (.kvimage / .kvlayer)",
            [
                (f"{p} build", "compile a repo into a .kvimage"),
                (f"{p} algebra", "inspect / compose KV cartridges"),
                (f"{p} audit", "skeptic audit of SHA-256 receipts"),
                (f"{p} images", "list local images"),
                (f"{p} inspect", "show image metadata and chunk stats"),
                (f"{p} verify-image", "check hashes and signatures"),
                (f"{p} push / pull", "share images via a registry or remote"),
                (f"{p} export / import", "move memory in and out as files"),
                (f"{p} keygen / sign", "create keys and sign images"),
                (f"{p} model pull", "fetch an ONNX embedder or reranker"),
            ],
        ),
    ]


def render_fancy_help(prog: str = "kvhawk", *, version: str | None = None, color: bool | None = None) -> str:
    """Return the boxed Hermes/Rook-style help screen as a string. Never blocks, never reads input."""
    pal = _Pal(_use_color(None) if color is None else bool(color))
    width = _term_width()
    ver = _version(version)
    inner = width - 4

    banner = [
        pal.hi(pal.bold(f"KVHAWK v{ver}")),
        pal.dim(TAGLINE),
    ]
    out: list[str] = [""]
    out += _box(banner, width, pal)
    for title, rows in _help_sections(prog):
        cmd_w = min(max(_vlen(c) for c, _ in rows) + 2, max(18, inner // 2))
        body = []
        for cmd, desc in rows:
            body.append(pal.cyan(_pad(cmd, cmd_w)) + pal.dim(desc))
        out.append("")
        out += _box(body, width, pal, title=pal.accent(pal.bold(title)))
    out.append("")
    out.append("  " + pal.dim(TIP_LINE))
    out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------------------
# Hardware, clients, live smoke diagnostic
# --------------------------------------------------------------------------------------
def _ram_gib() -> float:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MS()
            ms.dwLength = ctypes.sizeof(_MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))  # type: ignore[attr-defined]
            return round(ms.ullTotalPhys / 2**30, 1)
        except Exception:
            pass
    return 0.0


def _have_module(name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _probe_hardware() -> dict[str, Any]:
    """Real hardware probe via `kvhawk.up_gateway.detect_hardware_and_select_tier` (no torch)."""
    hw: dict[str, Any] = {
        "os": sys.platform,
        "arch": "",
        "cpu_count": os.cpu_count() or 1,
        "ram_gib": _ram_gib(),
        "gpus": [],
        "primary_gpu_name": None,
        "primary_vram_gib": 0.0,
        "cuda_available": False,
        "has_onnxruntime": _have_module("onnxruntime"),
        "has_tree_sitter": _have_module("tree_sitter_language_pack") or _have_module("tree_sitter"),
    }
    try:
        from .up_gateway import detect_hardware_and_select_tier

        prof = detect_hardware_and_select_tier().to_dict()
        for k in (
            "os", "arch", "cpu_count", "gpus", "primary_gpu_name", "primary_vram_gib", "cuda_available",
            "has_onnxruntime", "has_tree_sitter",
        ):
            if k in prof:
                hw[k] = prof[k]
        hw["gateway_tier"] = prof.get("selected_tier_key")
    except Exception as exc:
        hw["probe_error"] = f"{type(exc).__name__}: {exc}"
    return hw


def _fallback_detect_clients() -> list[dict[str, Any]]:
    home = Path.home()
    res = []
    for cid, name, exes, dirs in _CLIENT_TABLE:
        via = None
        for e in exes:
            if shutil.which(e):
                via = f"PATH:{e}"
                break
        if via is None:
            for d in dirs:
                try:
                    if (home / d).exists():
                        via = f"~/{d}"
                        break
                except OSError:
                    pass
        res.append({"id": cid, "name": name, "detected": via is not None, "via": via})
    return res


def _detect_clients() -> list[dict[str, Any]]:
    """Lazy `kvhawk.agent_kits.detect_installed_clients`, merged over a stdlib fallback."""
    base = _fallback_detect_clients()
    try:
        from .agent_kits import detect_installed_clients  # type: ignore[import-not-found]

        raw = detect_installed_clients()
    except Exception:
        return base
    found: set[str] = set()
    try:
        if isinstance(raw, dict):
            for k, v in raw.items():
                if v:
                    found.add(str(k).lower())
        else:
            for item in raw or []:
                if isinstance(item, dict):
                    if item.get("detected", item.get("installed", True)):
                        found.add(str(item.get("id") or item.get("name") or "").lower())
                else:
                    found.add(str(getattr(item, "id", item)).lower())
    except Exception:
        return base
    for c in base:
        keys = {c["id"], c["name"].lower(), c["name"].lower().replace(" ", "_"), c["name"].lower().replace(" ", "-")}
        if keys & found and not c["detected"]:
            c["detected"] = True
            c["via"] = "agent_kits"
    return base


def _recommend_tier(hw: dict[str, Any], clients: list[dict[str, Any]]) -> str:
    if not hw.get("has_onnxruntime"):
        return "offline"
    ollama = any(c["id"] == "ollama" and c["detected"] for c in clients)
    vram = float(hw.get("primary_vram_gib") or 0.0)
    if vram >= 8.0 or (ollama and int(hw.get("cpu_count") or 1) >= 8 and float(hw.get("ram_gib") or 0) >= 16):
        return "big"
    return "small"


_SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", "env", ".tox", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", "dist", "build", "target", ".next", ".cache", ".gradle", "site-packages",
    "vendor", ".idea", ".vscode", ".kvhawk",
}
_MAX_FILES = 40
_MAX_FILE_BYTES = 32_000
_WALK_ENTRY_CAP = 6000

_MINI_REPO: dict[str, str] = {
    "auth.py": '''"""Token auth helpers."""
import hashlib
import hmac
import time


class TokenError(Exception):
    pass


def sign_token(user_id, secret, ttl=3600):
    expiry = int(time.time()) + ttl
    payload = f"{user_id}:{expiry}"
    mac = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}:{mac}"


def verify_token(token, secret):
    try:
        user_id, expiry, mac = token.rsplit(":", 2)
    except ValueError:
        raise TokenError("malformed token")
    expected = hmac.new(secret.encode(), f"{user_id}:{expiry}".encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(mac, expected):
        raise TokenError("bad signature")
    if int(expiry) < time.time():
        raise TokenError("token expired")
    return user_id


def refresh_token(token, secret):
    user_id = verify_token(token, secret)
    return sign_token(user_id, secret)
''',
    "billing.py": '''"""Invoice and billing logic."""
from decimal import Decimal


class Invoice:
    def __init__(self, customer_id):
        self.customer_id = customer_id
        self.lines = []

    def add_line(self, sku, qty, unit_price):
        self.lines.append((sku, qty, Decimal(unit_price)))

    def subtotal(self):
        return sum(q * p for _, q, p in self.lines)

    def total(self, tax_rate=Decimal("0.08")):
        sub = self.subtotal()
        return (sub + sub * tax_rate).quantize(Decimal("0.01"))


def apply_discount(invoice, percent):
    factor = Decimal(1) - Decimal(percent) / Decimal(100)
    invoice.lines = [(s, q, p * factor) for s, q, p in invoice.lines]
    return invoice


def refund_amount(invoice, returned_skus):
    return sum(q * p for s, q, p in invoice.lines if s in returned_skus)
''',
    "cache.py": '''"""Tiny LRU cache with TTL."""
import time
from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity=128, ttl=60.0):
        self.capacity = capacity
        self.ttl = ttl
        self._data = OrderedDict()

    def get(self, key):
        item = self._data.get(key)
        if item is None:
            return None
        value, stamp = item
        if time.monotonic() - stamp > self.ttl:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    def put(self, key, value):
        self._data[key] = (value, time.monotonic())
        self._data.move_to_end(key)
        while len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def evict_expired(self):
        now = time.monotonic()
        stale = [k for k, (_, t) in self._data.items() if now - t > self.ttl]
        for k in stale:
            del self._data[k]
        return len(stale)
''',
    "api.ts": '''export interface User { id: string; name: string; email: string }

export async function fetchUser(id: string): Promise<User> {
  const res = await fetch(`/api/users/${id}`);
  if (!res.ok) {
    throw new Error(`fetchUser failed: ${res.status}`);
  }
  return (await res.json()) as User;
}

export async function updateUser(id: string, patch: Partial<User>): Promise<User> {
  const res = await fetch(`/api/users/${id}`, {
    method: "PATCH",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) {
    throw new Error(`updateUser failed: ${res.status}`);
  }
  return (await res.json()) as User;
}

export async function listUsers(limit = 50): Promise<User[]> {
  const res = await fetch(`/api/users?limit=${limit}`);
  return (await res.json()) as User[];
}
''',
    "router.ts": '''type Handler = (params: Record<string, string>) => string;

export class Router {
  private routes: Array<{ pattern: RegExp; keys: string[]; handler: Handler }> = [];

  add(path: string, handler: Handler): void {
    const keys: string[] = [];
    const pattern = new RegExp(
      "^" + path.replace(/:(\\w+)/g, (_m, k) => { keys.push(k); return "([^/]+)"; }) + "$",
    );
    this.routes.push({ pattern, keys, handler });
  }

  resolve(url: string): string {
    for (const r of this.routes) {
      const m = r.pattern.exec(url);
      if (m) {
        const params: Record<string, string> = {};
        r.keys.forEach((k, i) => { params[k] = m[i + 1]; });
        return r.handler(params);
      }
    }
    return "404 not found";
  }
}
''',
    "store.ts": '''export type Listener<T> = (state: T) => void;

export function createStore<T>(initial: T) {
  let state = initial;
  const listeners = new Set<Listener<T>>();

  function getState(): T {
    return state;
  }

  function setState(next: Partial<T>): void {
    state = { ...state, ...next };
    listeners.forEach((l) => l(state));
  }

  function subscribe(listener: Listener<T>): () => void {
    listeners.add(listener);
    return () => listeners.delete(listener);
  }

  return { getState, setState, subscribe };
}
''',
}


class _WsTok:
    """Minimal tokenizer shim (`encode`) so `ast_chunker` works without HF tokenizers."""

    _re = re.compile(r"\w+|[^\w\s]")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [hash(t) & 0x7FFFFFFF for t in self._re.findall(text)]


def _line_fallback_chunker(rel_path: str, content: str, tok: Any, block_size: int):
    lines = content.splitlines(keepends=True)
    out = []
    step = 40
    for i in range(0, len(lines), step):
        seg = lines[i : i + step]
        body = "".join(seg)
        out.append((i + 1, i + len(seg), f"# {rel_path}:{i + 1}-{i + len(seg)}\n{body}", body, tok.encode(body)))
    return out


def _smallest_first(files: list[Path]) -> list[Path]:
    def _sz(p: Path) -> int:
        try:
            return p.stat().st_size
        except OSError:
            return 1 << 30

    return sorted(files, key=_sz)


def _collect_sources(root: Path, exts: set[str], budget_s: float = 0.35) -> tuple[list[Path], bool]:
    """Bounded walk. Returns (files<=_MAX_FILES, truncated_as_huge)."""
    files: list[Path] = []
    visited = 0
    t0 = time.perf_counter()
    huge = False
    for dp, dns, fns in os.walk(root, followlinks=False):
        dns[:] = sorted(d for d in dns if d not in _SKIP_DIRS and not d.startswith("."))
        for fn in sorted(fns):
            visited += 1
            if os.path.splitext(fn)[1].lower() in exts:
                p = Path(dp) / fn
                try:
                    if 0 < p.stat().st_size <= _MAX_FILE_BYTES:
                        files.append(p)
                except OSError:
                    pass
            if len(files) >= _MAX_FILES:
                return _smallest_first(files), False
        visited += len(dns)
        if visited > _WALK_ENTRY_CAP or time.perf_counter() - t0 > budget_s:
            huge = True
            break
    return _smallest_first(files), huge


def _split_ident(name: str) -> list[str]:
    parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).replace("_", " ").split()
    return [p.lower() for p in parts if len(p) > 1]


def _smoke_compile_query(root: Path, files: list[Path], label: str) -> dict[str, Any]:
    """Real compile (AST chunking) + lexical query proof over `files`. Honest, bounded token estimate."""
    from . import ast_chunker as ac

    t0 = time.perf_counter()
    tok = _WsTok()
    chunks: list[tuple[str, Any]] = []  # (rel_path, AstChunk)
    sizes: dict[str, int] = {}
    ast_files = 0
    used = 0
    for p in files:
        if time.perf_counter() - t0 > 0.5:
            break
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = os.path.relpath(p, root).replace("\\", "/")
        try:
            cs, ast_used = ac.chunk_file_ast(rel, text, tok, 160, _line_fallback_chunker)
        except Exception:
            continue
        if not cs:
            continue
        used += 1
        ast_files += 1 if ast_used else 0
        sizes[rel] = len(text)
        chunks.extend((rel, c) for c in cs)

    query = ""
    returned_chars = 0
    raw_chars = 0
    hits: list[str] = []
    if chunks:
        # Query: identifier of a mid-file defined symbol, as an agent would ask ("where is X handled?").
        named = [c for _, c in chunks if getattr(c, "symbol_name", "")]
        pick = named[len(named) // 2] if named else chunks[len(chunks) // 2][1]
        terms = _split_ident(getattr(pick, "symbol_name", "")) or ["return"]
        query = " ".join(terms)
        df: dict[str, int] = {}
        toks_per: list[dict[str, int]] = []
        for _, c in chunks:
            tf: dict[str, int] = {}
            for t in re.findall(r"[A-Za-z_]\w+", c.text):
                for part in {t.lower(), *_split_ident(t)}:
                    tf[part] = tf.get(part, 0) + 1
            toks_per.append(tf)
            for t in tf:
                df[t] = df.get(t, 0) + 1
        n = len(chunks)
        scored = []
        for i, tf in enumerate(toks_per):
            s = 0.0
            for t in terms:
                if t in tf:
                    s += (1.0 + tf[t] ** 0.5) * (1.0 + (n / (1.0 + df.get(t, 0))) ** 0.5)
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        top = scored[:3]
        for _, i in top:
            rel, c = chunks[i]
            returned_chars += len(c.text)
            hits.append(f"{rel}:{c.line_start}-{c.line_end}")
        raw_chars = sum(sizes[r] for r in {chunks[i][0] for _, i in top})  # agent would `cat` these whole files
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    returned_tok = int(returned_chars / 4)
    raw_tok = int(raw_chars / 4)
    saved = round(100.0 * (1.0 - returned_tok / raw_tok), 1) if raw_tok > 0 and returned_tok <= raw_tok else 0.0
    return {
        "target": label,
        "root": str(root) if label == "project" else "<tempdir>",
        "files": used,
        "chunks": len(chunks),
        "ast_files": ast_files,
        "elapsed_ms": round(elapsed_ms, 1),
        "query": query,
        "hits": hits,
        "returned_tokens_est": returned_tok,
        "raw_tokens_est": raw_tok,
        "saved_pct": max(0.0, saved),
        "baseline": "whole files containing the top-3 hits (chars/4)",
        "ok": bool(chunks and hits),
    }


def _run_smoke(project_dir: Path, allow_temp_fallback: bool) -> dict[str, Any]:
    from .ast_chunker import EXT_TO_LANG

    exts = {e.lower() for e in EXT_TO_LANG}
    root = project_dir.expanduser()
    files: list[Path] = []
    huge = False
    try:
        root = root.resolve()
        is_home = root == Path.home().resolve()
        if root.is_dir() and not is_home:
            files, huge = _collect_sources(root, exts)
        else:
            is_home = True if root.is_dir() else is_home
    except OSError:
        is_home = True
    need_temp = (is_home or huge or len(files) < 2) and allow_temp_fallback
    if need_temp:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="kvhawk_smoke_") as td:
            tdp = Path(td)
            for name, body in _MINI_REPO.items():
                (tdp / name).write_text(body, encoding="utf-8")
            return _smoke_compile_query(tdp, sorted(tdp.iterdir()), "temp-sample")
    if not files:
        return {
            "target": "project", "root": str(root), "files": 0, "chunks": 0, "ast_files": 0, "elapsed_ms": 0.0,
            "query": "", "hits": [], "returned_tokens_est": 0, "raw_tokens_est": 0, "saved_pct": 0.0,
            "baseline": "n/a", "ok": False,
        }
    return _smoke_compile_query(root, files, "project")


def run_live_smoke_diagnostic(
    project_dir: str | Path = ".", *, allow_temp_fallback: bool = True
) -> dict[str, Any]:
    """Real doctor + hardware probe + bounded AST compile/query proof. JSON-serializable, ~<1.5s."""
    from concurrent.futures import ThreadPoolExecutor

    def _doctor() -> dict[str, Any]:
        try:
            from .ops import run_doctor

            return run_doctor()
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_doc = ex.submit(_doctor)
        f_hw = ex.submit(_probe_hardware)
        f_cl = ex.submit(_detect_clients)
        try:
            smoke = _run_smoke(Path(project_dir), allow_temp_fallback)
        except Exception as exc:
            smoke = {
                "target": "error", "files": 0, "chunks": 0, "elapsed_ms": 0.0, "returned_tokens_est": 0,
                "raw_tokens_est": 0, "saved_pct": 0.0, "ok": False, "error": f"{type(exc).__name__}: {exc}",
            }
        doctor, hardware, clients = f_doc.result(), f_hw.result(), f_cl.result()
    result = {"doctor": doctor, "hardware": hardware, "clients": clients, "smoke": smoke}
    return json.loads(json.dumps(result, default=str))


# --------------------------------------------------------------------------------------
# Setup actions (auto-wire / prompt)
# --------------------------------------------------------------------------------------
def _fallback_setup_prompt(size: str, project_dir: str) -> str:
    name, desc = TIERS.get(size, TIERS["small"])
    return (
        f"You are setting up KVHawk (pre-compiled AST block & superfact memory) for the project at {project_dir}.\n"
        f"1. Run `kvhawk doctor` and report any red checks.\n"
        f"2. Run `kvhawk model pull bge-small` unless the tier is OFFLINE (chosen tier: {name}: {desc}).\n"
        f"3. Run `kvhawk init --write --install-skills {project_dir}` to wire MCP + SKILL.md.\n"
        f"4. Verify with `kvhawk brief` then use `kvhawk search`, `kvhawk impact`, `kvhawk test` and "
        f"`kvhawk handoff` instead of re-reading whole files each turn.\n"
    )


def _render_setup_prompt(size: str, project_dir: str) -> str:
    try:
        from .agent_kits import render_agent_setup_prompt  # type: ignore[import-not-found]

        return str(render_agent_setup_prompt(size=size, project_dir=project_dir))
    except Exception:
        return _fallback_setup_prompt(size, project_dir)


def _copy_to_clipboard(text: str) -> str | None:
    import subprocess

    for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["pbcopy"], ["clip"]):
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, input=text.encode("utf-8"), timeout=3, check=True, capture_output=True)
                return cmd[0]
            except Exception:
                continue
    return None


def _call_flex(fn: Callable[..., Any], project_dir: str, **cands: Any) -> Any:
    """Call `fn` passing only kwargs it accepts; positional project_dir when no dir-like kwarg exists."""
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return fn(project_dir)
    kw = {k: v for k, v in cands.items() if k in params}
    dir_keys = [k for k in ("project_dir", "target", "root", "path") if k in params]
    if dir_keys:
        kw[dir_keys[0]] = project_dir
        return fn(**kw)
    return fn(project_dir, **kw)


def _pull_models(tier: str) -> list[tuple[str, str]]:
    """Returns [(level, message)]; never raises (offline-safe)."""
    if tier == "offline":
        return [("off", "OFFLINE tier: 0 MB download, using AST + lexical only")]
    res: list[tuple[str, str]] = []
    try:
        from .ops import pull_onnx_model
    except Exception as exc:
        return [("bad", f"model pull unavailable: {exc}")]
    targets = [("bge-small", "embedder")]
    if tier == "big":
        targets.append((_BIG_RERANKER_REPO, "INT8 reranker"))
    for spec, label in targets:
        try:
            r = pull_onnx_model(spec)
            res.append(("ok", f"{label} ready ({spec}){' · ' + str(r.get('onnx_path')) if isinstance(r, dict) and r.get('onnx_path') else ''}"))
        except Exception as exc:
            msg = str(exc).splitlines()[0][:100] if str(exc) else type(exc).__name__
            res.append(("warn", f"{label} not pulled ({msg}); falling back to AST + lexical. Retry: kvhawk model pull {spec}"))
    return res


def _wire(project_dir: str, tier: str, *, install_skills: bool, pull: bool, clients: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Pull models (optional), write MCP config, install agent kits. Never raises."""
    res: list[tuple[str, str]] = []
    if pull:
        res += _pull_models(tier)
    try:
        from .ops import init_mcp_config

        detected = [c["id"] for c in clients if c["detected"] and c["id"] in _MCP_WIRE_IDS]
        targets = detected or list(_MCP_WIRE_IDS)
        import inspect

        kw: dict[str, Any] = {"clients": targets, "project_dir": project_dir, "write": True}
        if "install_skills" in inspect.signature(init_mcp_config).parameters:
            kw["install_skills"] = install_skills
        out = init_mcp_config(project_dir, **kw)
        paths = [str(v.get("path", k)) if isinstance(v, dict) else k for k, v in (out.get("configs") or {}).items()]
        res.append(("ok", f"MCP wired for {', '.join(targets)} ({len(paths)} config file(s) written)"))
    except Exception as exc:
        res.append(("bad", f"MCP wiring failed: {type(exc).__name__}: {str(exc)[:120]}"))
    if install_skills:
        try:
            from .agent_kits import install_agent_kits  # type: ignore[import-not-found]

            _call_flex(install_agent_kits, project_dir, clients=[c["id"] for c in clients if c["detected"]], write=True)
            res.append(("ok", "Agent Skills (SKILL.md) + system instructions installed"))
        except ImportError:
            res.append(("warn", "agent_kits not available in this build; run `kvhawk install-skills` after upgrading"))
        except Exception as exc:
            res.append(("bad", f"Agent skills install failed: {type(exc).__name__}: {str(exc)[:120]}"))
    return res


def _print_receipt(rows: list[tuple[str, str]], out: TextIO, pal: _Pal) -> None:
    for level, msg in rows:
        glyph = {"ok": pal.green("✓"), "warn": pal.amber("!"), "bad": pal.red("✗"), "off": pal.dim("·")}[level]
        out.write(f"  {glyph} {msg}\n")


def _print_daily(out: TextIO, pal: _Pal, persona: str = "coding_agents") -> None:
    pkey = _normalize_persona(persona) or "coding_agents"
    cmds = PERSONA_CHEATSHEETS.get(pkey, DAILY_CMDS)
    plabel = PERSONAS[pkey][0]
    out.write("\n  " + pal.accent(pal.bold(f"Daily driver · {plabel}")) + "\n")
    w = max(len(c) for c, _ in cmds) + 2
    for cmd, desc in cmds:
        out.write("    " + pal.cyan(_pad(cmd, w)) + pal.dim(desc) + "\n")


# --------------------------------------------------------------------------------------
# 2. --skipcutscene
# --------------------------------------------------------------------------------------
def _hw_line(hw: dict[str, Any]) -> str:
    gpu = hw.get("primary_gpu_name")
    gpu_s = f"{gpu} {hw.get('primary_vram_gib', 0):g} GB" if gpu else "none"
    ram = hw.get("ram_gib") or 0
    ram_s = f"{ram:g} GB RAM" if ram else "RAM n/a"
    return f"CPU {hw.get('cpu_count', '?')} cores · {ram_s} · GPU {gpu_s}"


def _health_pills(diag: dict[str, Any], pal: _Pal) -> list[str]:
    doc, hw = diag.get("doctor", {}), diag.get("hardware", {})
    ort = bool((doc.get("onnxruntime") or {}).get("available", hw.get("has_onnxruntime")))
    ts_d = doc.get("tree_sitter") or {}
    ts = bool(ts_d.get("parser_smoke_ok") or ts_d.get("language_pack_available") or hw.get("has_tree_sitter"))
    uds = doc.get("uds") or doc.get("daemon") or {}
    uds_ok = bool(uds.get("healthy"))
    uds_avail = bool(uds.get("available"))
    pills = [
        pal.pill("ONNX", "ok" if ort else "warn"),
        pal.pill("Tree-sitter", "ok" if ts else "warn"),
        pal.pill("Hardware", "ok" if "probe_error" not in hw else "warn"),
        pal.pill("UDS", "ok" if uds_ok else ("warn" if uds_avail else "off")),
    ]
    if hw.get("cuda_available"):
        pills.insert(2, pal.pill("GPU", "ok"))
    return pills


def _proof_line(smoke: dict[str, Any]) -> str:
    if not smoke.get("ok"):
        return f"no indexable sources found ({smoke.get('files', 0)} files); try `kvhawk demo`"
    where = "sample repo" if smoke.get("target") == "temp-sample" else "project"
    return (
        f"{smoke['files']} files -> {smoke['chunks']} AST chunks in {smoke['elapsed_ms']:g} ms ({where}) "
        f"| sample query saved ~{smoke['saved_pct']:g}% tokens "
        f"({smoke['returned_tokens_est']} vs {smoke['raw_tokens_est']})"
    )


def _clients_rows(clients: list[dict[str, Any]], pal: _Pal, width: int, label_w: int) -> list[str]:
    """Detected-AI chips wrapped to `width`, first row prefixed with the AIs label."""
    rows: list[str] = []
    cur, cur_w = "", 0
    for c in clients:
        chip = (pal.green("✓ ") + c["name"]) if c["detected"] else pal.dim("· " + c["name"])
        w = _vlen(chip)
        if cur and cur_w + 2 + w > width:
            rows.append(cur)
            cur, cur_w = "", 0
        cur += ("  " if cur else "") + chip
        cur_w += (2 if cur_w else 0) + w
    if cur:
        rows.append(cur)
    return [pal.dim(_pad("AIs" if i == 0 else "", label_w)) + r for i, r in enumerate(rows)]


def run_skipcutscene(
    project_dir: str | Path = ".",
    *,
    size: str | None = None,
    persona: str | None = None,
    wire: bool = False,
    install_skills: bool = False,
    json_out: bool = False,
    stream: TextIO | None = None,
) -> int:
    """Zero-prompt diagnostics card (`kvhawk --skipcutscene`). Never reads stdin."""
    out = _safe_stream(stream or sys.stdout)
    cfg = _load_tui_config()
    chosen_persona = _normalize_persona(persona) or _normalize_persona(cfg.get("persona")) or "coding_agents"
    diag = run_live_smoke_diagnostic(project_dir)
    hw, clients, smoke = diag["hardware"], diag["clients"], diag["smoke"]
    tier = size.strip().lower() if size and size.strip().lower() in TIERS else _recommend_tier(hw, clients)
    ver = _version()

    wire_rows: list[tuple[str, str]] = []
    if wire:
        wire_rows = _wire(
            str(project_dir), tier, install_skills=install_skills,
            pull=bool(size) and tier != "offline", clients=clients,
        )

    if json_out:
        payload = {
            "version": ver,
            "project_dir": str(project_dir),
            "persona": chosen_persona,
            "recommended_tier": tier,
            **diag,
        }
        if wire:
            payload["wire"] = [{"level": lv, "message": m} for lv, m in wire_rows]
        out.write(json.dumps(payload, indent=2, default=str) + "\n")
        return 0

    pal = _Pal(_use_color(out))
    width = _term_width()
    tname, tdesc = TIERS[tier]
    plabel = PERSONAS[chosen_persona][0]
    inner_w = width - 4 - 8

    def row(label: str, text: str, paint: Callable[[str], str] = lambda x: x) -> list[str]:
        parts = _wrap(text, inner_w)
        return [pal.dim(_pad(label if i == 0 else "", 8)) + paint(p) for i, p in enumerate(parts)]

    body = row("HOST", _hw_line(hw))
    body += [pal.dim(_pad("HEALTH", 8)) + " ".join(_health_pills(diag, pal))]
    body += [pal.dim(_pad("PERSONA", 8)) + pal.accent(plabel)]
    body += [pal.dim(_pad("MODEL", 8)) + pal.hi(f"{tname}: {tdesc}") + pal.dim("  (recommended)" if not size else "  (chosen)")]
    body += _clients_rows(clients, pal, inner_w, 8)
    body += row("PROOF", _proof_line(smoke), pal.green if smoke.get("ok") else pal.amber)
    out.write("\n")
    out.write("\n".join(_box(body, width, pal, title=pal.hi(pal.bold(f"KVHAWK v{ver}")) + pal.dim(" · --skipcutscene"))))
    out.write("\n")
    if wire_rows:
        out.write("\n")
        _print_receipt(wire_rows, out, pal)
    _print_daily(out, pal, persona=chosen_persona)
    out.write("\n  " + pal.dim("Wire everything interactively: ") + pal.cyan("kvhawk setup") + "\n\n")
    try:
        out.flush()
    except Exception:
        pass
    return 0


# --------------------------------------------------------------------------------------
# 3. Interactive walkthrough
# --------------------------------------------------------------------------------------
class _State:
    def __init__(self, tier: str, persona: str = "coding_agents") -> None:
        self.step = 0
        self.persona = _normalize_persona(persona) or "coding_agents"
        self.tier = tier
        self.action = "auto"
        self.research = False
        self.msg = ""
        self.diag: dict[str, Any] | None = None


def _header(st: _State, pal: _Pal, title: str) -> str:
    dots = " ".join(pal.hi("●") if i == st.step else (pal.accent("●") if i < st.step else pal.dim("○")) for i in (0, 1, 2, 3))
    return f"{pal.hi(pal.bold('KVHAWK v' + _version()))}  {dots}  {pal.bold(f'Step {st.step} / 3')}  {pal.dim('·')}  {pal.accent(title)}"


def _select_row(selected: bool, key: str, label: str, pal: _Pal) -> str:
    mark = pal.hi("▸") if selected else " "
    txt = f"[{key}] {label}"
    return f"{mark} {pal.hi(pal.bold(txt)) if selected else txt}"


def _frame_step0(st: _State, pal: _Pal, width: int) -> list[str]:
    inner = width - 4
    body = [pal.accent(pal.bold("Pick your workflow (1-keypress)"))]
    body += [pal.dim("Tailors your 3-command cheat sheet and is remembered by --skipcutscene."), ""]
    for idx, pkey in enumerate(PERSONA_ORDER, start=1):
        label, sub = PERSONAS[pkey]
        body.append(_select_row(st.persona == pkey, str(idx), label, pal))
        body += [pal.dim(x) for x in _wrap(sub, inner - 4, indent="    ", hang="    ")]
    return body


def _frame_step1(st: _State, hw: dict[str, Any], pal: _Pal, width: int) -> list[str]:
    inner = width - 4
    ort = pal.green("ONNX ✓") if hw.get("has_onnxruntime") else pal.amber("ONNX ✗")
    ts = pal.green("Tree-sitter ✓") if hw.get("has_tree_sitter") else pal.amber("Tree-sitter ✗")
    body = [pal.dim("Detected: ") + f"{_hw_line(hw)} · {ort} · {ts}", ""]
    explain = (
        "KVHawk pre-compiles your code into AST blocks and superfact memory (native_ingest + Tree-sitter, "
        "stored as .kvimage / .kvlayer). Cloud CLIs (Claude Code, Codex, agy, Cursor, Hermes) and local AIs "
        "(Ollama, llama.cpp, LM Studio) then fetch exact code blocks and call graphs in <15ms instead of "
        "re-reading and re-tokenizing whole files every turn."
    )
    body += _wrap(explain, inner)
    body += ["", pal.accent(pal.bold("Pick your model tier"))]
    rows = {
        "small": ("1", "SMALL — Fast Laptop & Cloud CLIs (~33 MB)",
                  "bge-small INT8 (33.1 MiB) · 0 GPU · <15ms search · cuts cloud token burn 80–95%"),
        "big": ("2", "BIG   — Deep Monorepo & Local AI (~56 MB)",
                "bge-small (33.1 MiB) + ms-marco-MiniLM-L-6 INT8 reranker (22.8 MiB) + local gateway hook"),
        "offline": ("0", "OFFLINE — Zero-Download AST + Lexical (0 MB)",
                    "0 MB download · pure Tree-sitter + superfact graph · instant start"),
    }
    for t in _TIER_ORDER:
        k, label, sub = rows[t]
        body.append(_select_row(st.tier == t, k, label, pal))
        body += [pal.dim(x) for x in _wrap(sub, inner - 4, indent="    ", hang="    ")]
    return body


_RESEARCH = (
    ("AST Block & Superfact Index", "Tree-sitter splits code on function/class boundaries; symbols, imports, refs and inheritance are stored as pre-compiled superfacts."),
    ("Call-Graph Blast Radius & Selective Tests", "`impact` walks the reverse call graph from changed symbols; `test` runs only the affected tests."),
    ("Cross-Agent Handoff (.kvlayer)", "`handoff` / `pickup` pack session state so a different agent resumes without re-reading the repo."),
    ("Secret Firewall", "Scrubs credentials and secrets before blocks leave the machine."),
    ("Signed Portable .kvimage", "`build` / `sign` / `verify-image` ship memory as a hash-pinned, signed artifact."),
    ("Research Track: Plato's Light 3-bit .kvlight & KV-ISA", "Research: 3-bit KV spokes and self-editing KV instructions. Not needed for daily use."),
)


def _frame_step2(st: _State, clients: list[dict[str, Any]], pal: _Pal, width: int) -> list[str]:
    inner = width - 4
    if st.research:
        body = [pal.accent(pal.bold("Research & Primitives — detail")), ""]
        for name, desc in _RESEARCH:
            body.append(pal.hi("◆ " + name))
            body += [pal.dim(x) for x in _wrap(desc, inner - 2, indent="  ", hang="  ")]
        body += ["", pal.dim("Press r or Esc to go back")]
        return body
    lw = (inner - 3) // 2
    rw = inner - 3 - lw
    left = [pal.accent(pal.bold("Core Primitives & Applications")), ""]
    for name, _ in _RESEARCH:
        left += [pal.cyan("◆ ") + x if i == 0 else "  " + x for i, x in enumerate(_wrap(name, lw - 2))]
    left += ["", pal.dim("[r] research & primitives detail")]
    right = [pal.accent(pal.bold("Detected AIs on This Box")), ""]
    for c in clients:
        right.append((pal.green("✓ ") + c["name"]) if c["detected"] else pal.dim("· " + c["name"] + "  not found"))
    right += ["", pal.accent(pal.bold("Setup action"))]
    acts = {
        "auto": ("a", "Auto-wire MCP + Agent Skills (SKILL.md) + System Instructions now"),
        "prompt": ("p", "Print / copy setup prompt to hand to my AI agent"),
        "none": ("n", "Skip wiring for now (just run diagnostics)"),
    }
    for a in _ACTION_ORDER:
        k, label = acts[a]
        sel = st.action == a
        lines = _wrap(f"[{k}] {label}", rw - 2, hang="    ")
        for i, x in enumerate(lines):
            pre = (pal.hi("▸ ") if sel else "  ") if i == 0 else "  "
            right.append(pre + (pal.hi(pal.bold(x)) if sel else x))
    return _columns(left, right, lw, rw, gap=pal.border(" │ "))


def _frame_step3(st: _State, pal: _Pal, width: int) -> list[str]:
    inner = width - 4
    diag = st.diag or {}
    smoke = diag.get("smoke", {})
    tname, tdesc = TIERS[st.tier]
    plabel = PERSONAS[st.persona][0]
    act = {"auto": "auto-wire MCP + skills", "prompt": "print setup prompt", "none": "diagnostics only"}[st.action]
    body = [
        pal.accent(pal.bold("Live diagnostics proof")),
        *[(pal.green if smoke.get("ok") else pal.amber)(x) for x in _wrap(_proof_line(smoke), inner)],
        " ".join(_health_pills(diag, pal)) if diag else "",
        pal.dim(f"Chosen: {plabel} · {tname} ({tdesc}) · action: {act}"),
        "",
    ]
    star = pal.amber("★") + f" Like what you see? Star {GITHUB_REPO} on GitHub " + pal.hi("[g]")
    body.append(star)
    body.append("")
    body.append(pal.accent(pal.bold("Coming soon")))
    body += [pal.dim(x) for x in _wrap(TEASER, inner)]
    return body


_FOOTERS = {
    0: "1/2/3 pick & next · ↑/↓ move · Enter next · s skip cutscene · q quit",
    1: "↑/↓ or 1/2/0 choose · ← back · Enter next · s skip cutscene · q quit",
    2: "a/p/n action · r research detail · ← back · Enter next · s skip · q quit",
    3: "Enter Accept & execute chosen setup · g star repo · ← back · q quit",
}


def _normalize_key(raw: Any) -> str:
    """Map raw input (names, escape sequences, chars) onto: up down left right enter esc quit or a single char."""
    if raw is None:
        return "quit"
    k = str(raw)
    if k == "":
        return "quit"
    low = k.lower()
    named = {
        "up": "up", "down": "down", "left": "left", "right": "right", "enter": "enter", "return": "enter",
        "esc": "esc", "escape": "esc", "quit": "quit",
        "\x1b[a": "up", "\x1b[b": "down", "\x1b[c": "right", "\x1b[d": "left",
        "\x1boa": "up", "\x1bob": "down", "\x1boc": "right", "\x1bod": "left",
        "\r": "enter", "\n": "enter", "\r\n": "enter", "\x1b": "esc", "\x03": "quit", "\x04": "quit",
    }
    if low in named:
        return named[low]
    return low[:1]


def _read_key_posix() -> str:
    import select

    fd = sys.stdin.fileno()
    ch = os.read(fd, 1).decode("utf-8", "ignore")
    if ch == "\x1b":
        seq = ch
        while select.select([fd], [], [], 0.05)[0] and len(seq) < 8:
            seq += os.read(fd, 1).decode("utf-8", "ignore")
            if seq[-1].isalpha() or seq[-1] == "~":
                break
        return seq
    return ch


def _enter_cbreak_posix() -> tuple[int, Any] | None:
    if os.name == "nt":
        return None
    try:
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        tty.setcbreak(fd, termios.TCSADRAIN)
        return (fd, old)
    except Exception:
        return None


def _restore_cbreak_posix(saved: tuple[int, Any] | None) -> None:
    if saved is None:
        return
    try:
        import termios

        fd, old = saved
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    except Exception:
        pass


def _read_key_windows() -> str:
    import msvcrt  # type: ignore[import-not-found]

    ch = msvcrt.getwch()
    if ch in ("\x00", "\xe0"):
        return {"H": "up", "P": "down", "K": "left", "M": "right"}.get(msvcrt.getwch(), "")
    return ch


def _default_reader() -> Callable[[], str]:
    return _read_key_windows if os.name == "nt" else _read_key_posix


def _star_repo() -> str:
    import subprocess

    gh = shutil.which("gh")
    if gh:
        try:
            if subprocess.run([gh, "auth", "status"], capture_output=True, timeout=6).returncode == 0:
                r = subprocess.run(
                    [gh, "api", "-X", "PUT", f"user/starred/{GITHUB_REPO}"], capture_output=True, timeout=10
                )
                if r.returncode == 0:
                    return f"★ Starred {GITHUB_REPO}. Thank you!"
        except Exception:
            pass
    return f"Star us: {GITHUB_URL}"


def run_walkthrough(
    project_dir: str | Path = ".",
    *,
    skip_cutscene: bool = False,
    non_interactive: bool = False,
    persona: str | None = None,
    stream: TextIO | None = None,
    input_fn: Callable[[], str] | None = None,
) -> int:
    """Keyboard-driven TUI (Step 0 persona + Steps 1-3). Falls back to `run_skipcutscene` for pipes/agents."""
    out = stream or sys.stdout

    def _is_tty(s: Any) -> bool:
        try:
            return bool(s.isatty())
        except Exception:
            return False

    interactive = input_fn is not None or (_is_tty(sys.stdin) and _is_tty(out))
    if skip_cutscene or non_interactive or not interactive:
        return run_skipcutscene(project_dir, persona=persona, stream=out)

    pal = _Pal(_use_color(out))
    reader = input_fn or _default_reader()
    tty_out = _is_tty(out)
    hw = _probe_hardware()
    clients = _detect_clients()
    cfg = _load_tui_config()
    init_persona = _normalize_persona(persona) or _normalize_persona(cfg.get("persona")) or "coding_agents"
    st = _State(_recommend_tier(hw, clients), persona=init_persona)
    pdir = str(project_dir)

    def draw() -> None:
        width = _term_width()
        if st.step == 0:
            title, body = "Choose Your Workflow", _frame_step0(st, pal, width)
        elif st.step == 1:
            title, body = "The Two Models & How KVHawk Works", _frame_step1(st, hw, pal, width)
        elif st.step == 2:
            title, body = "Research, Primitives & Applications", _frame_step2(st, clients, pal, width)
        else:
            title, body = "Live Diagnostics Proof & Accept", _frame_step3(st, pal, width)
        lines = [""] + _box(body, width, pal, title=_header(st, pal, title))
        lines.append("  " + pal.dim(_FOOTERS[st.step]))
        if st.msg:
            lines.append("  " + pal.amber(st.msg))
        if tty_out:
            out.write("\x1b[H\x1b[2J")
        else:
            out.write("\n" + "─" * 40 + "\n")
        out.write("\n".join(lines) + "\n")
        out.flush()

    outcome = "quit"
    delegated_rc: int | None = None
    saved_tty = _enter_cbreak_posix() if (input_fn is None and _is_tty(sys.stdin)) else None
    if tty_out:
        out.write("\x1b[?1049h\x1b[?25l")
    try:
        while True:
            if st.step == 3 and st.diag is None:
                out.write("\n  " + pal.dim("running live diagnostics…") + "\n")
                out.flush()
                st.diag = run_live_smoke_diagnostic(pdir)
            draw()
            st.msg = ""
            try:
                key = _normalize_key(reader())
            except (EOFError, StopIteration, KeyboardInterrupt, OSError):
                key = "quit"
            if key == "quit" or key == "q":
                outcome = "quit"
                break
            if key == "s":
                outcome = "skip"
                break
            if st.step == 0:
                if key in _PERSONA_KEYS:
                    st.persona = _PERSONA_KEYS[key]
                    _save_tui_config({"persona": st.persona})
                    st.step = 1
                elif key in ("up", "down"):
                    i = PERSONA_ORDER.index(st.persona) + (1 if key == "down" else -1)
                    st.persona = PERSONA_ORDER[i % len(PERSONA_ORDER)]
                elif key in ("enter", "right"):
                    _save_tui_config({"persona": st.persona})
                    st.step = 1
            elif st.step == 1:
                if key in _TIER_KEYS:
                    st.tier = _TIER_KEYS[key]
                elif key in ("up", "down"):
                    i = _TIER_ORDER.index(st.tier) + (1 if key == "down" else -1)
                    st.tier = _TIER_ORDER[i % 3]
                elif key == "left":
                    st.step = 0
                elif key in ("enter", "right"):
                    st.step = 2
            elif st.step == 2:
                if key in _ACTION_KEYS:
                    st.action = _ACTION_KEYS[key]
                elif key in ("up", "down") and not st.research:
                    i = _ACTION_ORDER.index(st.action) + (1 if key == "down" else -1)
                    st.action = _ACTION_ORDER[i % 3]
                elif key == "r":
                    st.research = not st.research
                elif key == "esc":
                    st.research = False
                elif key == "left":
                    if st.research:
                        st.research = False
                    else:
                        st.step = 1
                elif key in ("enter", "right"):
                    st.research = False
                    st.step = 3
            else:
                if key == "g":
                    st.msg = _star_repo()
                elif key == "left":
                    st.step = 2
                elif key == "enter":
                    outcome = "accept"
                    break
    finally:
        _restore_cbreak_posix(saved_tty)
        if tty_out:
            out.write("\x1b[?25h\x1b[?1049l")
            out.flush()

    if outcome == "skip":
        delegated_rc = run_skipcutscene(project_dir, persona=st.persona, stream=out)
        return delegated_rc
    if outcome == "quit":
        out.write("  " + pal.dim("Aborted. Run `kvhawk --skipcutscene` any time for diagnostics.") + "\n")
        return 0

    # ---- Accept: execute chosen setup ----
    _save_tui_config({"persona": st.persona, "tier": st.tier})
    tname, tdesc = TIERS[st.tier]
    plabel = PERSONAS[st.persona][0]
    out.write("\n  " + pal.hi(pal.bold("KVHAWK setup")) + pal.dim(f" · {plabel} · {tname}: {tdesc} · action: {st.action}") + "\n\n")
    if st.action == "auto":
        rows = _wire(pdir, st.tier, install_skills=True, pull=st.tier != "offline", clients=clients)
        _print_receipt(rows, out, pal)
    elif st.action == "prompt":
        text = _render_setup_prompt(st.tier, pdir)
        out.write(text.rstrip("\n") + "\n\n")
        used = _copy_to_clipboard(text)
        if used:
            _print_receipt([("ok", f"Prompt copied to clipboard ({used})")], out, pal)
    else:
        diag = st.diag or {}
        _print_receipt([("off", "Wiring skipped. " + _proof_line(diag.get("smoke", {})))], out, pal)
    _print_daily(out, pal, persona=st.persona)
    out.write("\n")
    out.flush()
    return 0
