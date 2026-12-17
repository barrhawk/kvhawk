"""Repo ignore rules (.gitignore / .kvhawkignore) and dual filename + inline secret firewall."""
from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SKIP_DIRS = frozenset({
    ".git", ".kvhawk", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache",
    "node_modules", ".venv", "venv", "dist", "build", ".egg-info",
    ".gemini", ".cursor", ".claude", ".vscode", ".idea",
})

DEFAULT_SKIP_LOCKFILES: frozenset[str] = frozenset({
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Cargo.lock",
    "poetry.lock",
    "uv.lock",
    "composer.lock",
    "Gemfile.lock",
})

DEFAULT_SKIP_GENERATED_GLOBS: tuple[str, ...] = (
    "*.min.js",
    "*.min.css",
    "*.map",
    "*.bundle.js",
    "*.po",
    "*.pot",
    "*.mo",
    "*_pb2.py",
    "*_pb2_grpc.py",
)

DEFAULT_SKIP_DATA_BLOB_EXTS: frozenset[str] = frozenset({
    ".jsonl",
    ".json",
    ".csv",
    ".tsv",
    ".txt",
    ".log",
})

DEFAULT_MAX_DATA_BLOB_BYTES: int = 256 * 1024


def is_oversized_data_blob(
    path_or_name: str,
    size_bytes: int,
    max_bytes: int = DEFAULT_MAX_DATA_BLOB_BYTES,
) -> bool:
    """Return True if `path_or_name` is a non-code data/trace blob exceeding `max_bytes`."""
    if size_bytes <= max_bytes:
        return False
    low = str(path_or_name or "").lower()
    dot = low.rfind(".")
    return dot > 0 and low[dot:] in DEFAULT_SKIP_DATA_BLOB_EXTS

HARD_SECRET_FILE_GLOBS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.env",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.kdbx",
    "*.gpg",
    "*.asc",
    "*.ppk",
    "id_rsa",
    "id_rsa.*",
    "id_ed25519",
    "id_ed25519.*",
    "id_ecdsa",
    "id_ecdsa.*",
    "id_dsa",
    "id_dsa.*",
    "*_token",
    "*_tokens",
    "*.token",
    "*_secret",
    "*_secrets",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".htpasswd",
    "credentials.json",
    "*.credentials",
    "*credentials*.json",
    "service_account*.json",
    "secrets.yaml",
    "secrets.yml",
    "secrets.json",
    "*secret*.json",
)


def _compile_secret_glob_regex() -> re.Pattern[str]:
    parts: list[str] = []
    for g in HARD_SECRET_FILE_GLOBS:
        # fnmatch.translate wraps (?s:...)\\Z — strip trailing \\Z cleanly for one combined alternation.
        pat = fnmatch.translate(g)
        if pat.endswith(r"\Z"):
            pat = pat[:-2]
        parts.append(f"(?:{pat})")
    return re.compile(r"^(?:" + "|".join(parts) + r")\Z")


_SECRET_GLOB_RE = _compile_secret_glob_regex()


def _glob_to_regex(pat: str, anchored: bool) -> re.Pattern[str]:
    """Translate a gitignore-style pattern slice into a compiled anchored regex."""
    i = 0
    n = len(pat)
    out = ["^" if anchored else "(?:^|/)"]
    while i < n:
        c = pat[i]
        if c == "*":
            if i + 1 < n and pat[i + 1] == "*":
                if i + 2 < n and pat[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                    continue
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and pat[j] in ("!", "^"):
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape(c))
                i += 1
            else:
                cls_body = pat[i + 1 : j]
                if cls_body.startswith("!"):
                    cls_body = "^" + cls_body[1:]
                out.append(f"[{cls_body}]")
                i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    out.append("(?:$|/)")
    return re.compile("".join(out))


@dataclass(frozen=True)
class _IgnoreRule:
    base_prefix: str
    negated: bool
    dir_only: bool
    regex: re.Pattern[str]
    file_only: bool = False

    def matches(self, rel_posix: str, is_dir: bool) -> bool:
        if self.file_only and is_dir:
            return False
        if self.base_prefix:
            if not rel_posix.startswith(self.base_prefix):
                return False
            sub = rel_posix[len(self.base_prefix) :]
        else:
            sub = rel_posix
        if not sub:
            return False
        m = self.regex.search(sub)
        if not m:
            return False
        if self.dir_only:
            # Matches either the directory itself or any path nested inside it
            return is_dir or m.end() < len(sub) or m.group(0).endswith("/")
        return True


def _glob_fragment_to_regex(pat: str) -> str:
    """Convert a single-segment filename glob into a regex fragment (without anchors)."""
    out: list[str] = []
    i = 0
    n = len(pat)
    while i < n:
        c = pat[i]
        if c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)


def _compile_default_generated_rule() -> _IgnoreRule:
    parts = [re.escape(name) for name in sorted(DEFAULT_SKIP_LOCKFILES)]
    parts.extend(_glob_fragment_to_regex(g) for g in DEFAULT_SKIP_GENERATED_GLOBS)
    rx = re.compile(r"(?:^|/)(?:" + "|".join(parts) + r")\Z")
    return _IgnoreRule(base_prefix="", negated=False, dir_only=False, regex=rx, file_only=True)


_DEFAULT_GENERATED_RULE = _compile_default_generated_rule()


def _parse_ignore_file(path: Path, base_prefix: str) -> list[_IgnoreRule]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    rules: list[_IgnoreRule] = []
    for raw in lines:
        ln = raw.rstrip("\r")
        if not ln or (ln.startswith("#") and not ln.startswith("\\#")):
            continue
        if ln.endswith(" ") and not ln.endswith("\\ "):
            ln = ln.rstrip(" ")
        ln = ln.replace("\\ ", " ")
        negated = False
        if ln.startswith("!") and not ln.startswith("\\!"):
            negated = True
            ln = ln[1:]
        elif ln.startswith("\\!") or ln.startswith("\\#"):
            ln = ln[1:]
        if not ln:
            continue
        dir_only = ln.endswith("/")
        if dir_only:
            ln = ln.rstrip("/")
        if not ln:
            continue
        anchored = "/" in ln
        if ln.startswith("/"):
            ln = ln[1:]
        rules.append(_IgnoreRule(base_prefix=base_prefix, negated=negated, dir_only=dir_only, regex=_glob_to_regex(ln, anchored)))
    return rules


def is_secret_basename(name: str) -> bool:
    """Fast basename-only secret check used in the hot scandir stat loop."""
    low = name.lower()
    return low.startswith(".kvhawk_") or (_SECRET_GLOB_RE.match(low) is not None)


def is_secret_filename(rel_path: str) -> bool:
    """Return True if path matches un-overridable secret file patterns (.env*, *.pem, id_rsa, *_token, etc.)."""
    norm = str(rel_path).strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    norm = norm.lstrip("/")
    if not norm:
        return False
    low = norm.lower()
    slash = low.rfind("/")
    base = low[slash + 1 :] if slash >= 0 else low
    if base.startswith(".kvhawk_"):
        return True
    if _SECRET_GLOB_RE.match(base) is not None:
        return True
    return slash >= 0 and _SECRET_GLOB_RE.match(low) is not None


class IgnoreFirewall:
    """Respects .gitignore + .kvhawkignore while hard-blocking secret filenames regardless of '!' negations."""

    def __init__(
        self,
        repo_root: Path | None = None,
        block_secrets: bool = True,
        skip_generated: bool = True,
        max_data_blob_bytes: int = DEFAULT_MAX_DATA_BLOB_BYTES,
    ):
        self.repo_root = Path(repo_root).resolve() if repo_root is not None else None
        self.block_secrets = bool(block_secrets)
        self.skip_generated = bool(skip_generated)
        self.max_data_blob_bytes = max(0, int(max_data_blob_bytes))
        self._dir_rules_cache: dict[str, list[_IgnoreRule]] = {}
        if self.repo_root is not None or self.skip_generated:
            self._load_dir_rules("")

    def _load_dir_rules(self, rel_dir: str) -> list[_IgnoreRule]:
        if rel_dir in self._dir_rules_cache:
            return self._dir_rules_cache[rel_dir]
        rules: list[_IgnoreRule] = []
        if rel_dir:
            parent = rel_dir.rsplit("/", 1)[0] if "/" in rel_dir else ""
            rules.extend(self._load_dir_rules(parent))
        elif self.skip_generated:
            rules.append(_DEFAULT_GENERATED_RULE)
        if self.repo_root is not None:
            dpath = self.repo_root / rel_dir if rel_dir else self.repo_root
            prefix = f"{rel_dir}/" if rel_dir else ""
            for fname in (".gitignore", ".kvhawkignore"):
                ig = dpath / fname
                if ig.is_file():
                    rules.extend(_parse_ignore_file(ig, prefix))
        self._dir_rules_cache[rel_dir] = rules
        return rules

    def rules_for_dir(self, rel_dir: str) -> list[_IgnoreRule]:
        return self._load_dir_rules(rel_dir)

    def rules_for_path(self, rel_posix: str) -> list[_IgnoreRule]:
        slash = rel_posix.rfind("/")
        rel_dir = rel_posix[:slash] if slash >= 0 else ""
        return self._load_dir_rules(rel_dir)

    def is_ignored_with_rules(self, norm: str, rules: list[_IgnoreRule], is_dir: bool = False) -> bool:
        if not rules:
            return False
        parts = norm.split("/")
        ignored = False
        for rule in rules:
            if rule.dir_only and not is_dir:
                dir_match = any(
                    rule.matches("/".join(parts[:k]), is_dir=True)
                    for k in range(1, len(parts))
                )
                hit = dir_match
            else:
                hit = rule.matches(norm, is_dir=is_dir)
            if hit:
                ignored = not rule.negated
        return ignored

    def is_ignored(self, rel_path: str, is_dir: bool = False) -> bool:
        norm = str(rel_path).strip().replace("\\", "/").strip("/")
        if not norm:
            return False
        parts = norm.split("/")
        if any(p in DEFAULT_SKIP_DIRS or p.endswith(".egg-info") for p in parts):
            return True
        if self.repo_root is None and not self.skip_generated:
            return False
        rules = self.rules_for_path(norm)
        return self.is_ignored_with_rules(norm, rules, is_dir=is_dir)

    def should_skip(
        self,
        rel_path: str,
        is_dir: bool = False,
        *,
        file_size: int | None = None,
    ) -> tuple[bool, str]:
        """Return (skip, reason) where reason is 'secret_filename', 'oversized_data_blob', 'ignored', or 'ok'."""
        if self.block_secrets and not is_dir and is_secret_filename(rel_path):
            return True, "secret_filename"
        if (
            self.skip_generated
            and not is_dir
            and file_size is not None
            and self.max_data_blob_bytes > 0
            and is_oversized_data_blob(rel_path, int(file_size), max_bytes=self.max_data_blob_bytes)
        ):
            return True, "oversized_data_blob"
        if self.is_ignored(rel_path, is_dir=is_dir):
            return True, "ignored"
        return False, "ok"


def _compile_inline_secret_patterns() -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Assemble inline secret regexes from string fragments so source/scanners stay clean."""
    pk_begin = "-----BEGIN " + r"[A-Z0-9 ]*PRIVATE KEY-----"
    pk_end = r"(?:[\s\S]*?-----END " + r"[A-Z0-9 ]*PRIVATE KEY-----|[^\n]*)"
    specs = [
        ("private_key", pk_begin + pk_end),
        ("github_classic_pat", "gh" + r"[pousr]_[A-Za-z0-9]{16,}"),
        ("github_fine_pat", "github" + r"_pat_[A-Za-z0-9_]{16,}"),
        ("aws_access_key", "AK" + r"IA[0-9A-Z]{16}"),
        ("google_api_key", "AI" + r"za[0-9A-Za-z_-]{20,}"),
        ("sk_secret_key", "sk" + r"-(?:proj-|live-|test-|ant-)?[A-Za-z0-9_-]{12,}"),
        ("gitlab_pat", "gl" + r"pat-[A-Za-z0-9_-]{14,}"),
        ("slack_token", "xox" + r"[baprs]-[0-9A-Za-z-]{10,}"),
        ("hf_token", "hf" + r"_[A-Za-z0-9]{18,}"),
        ("bearer_token", "Bear" + r"er\s+[A-Za-z0-9._-]{20,}"),
    ]
    return tuple((kind, re.compile(pat)) for kind, pat in specs)


_REDACT_PATTERNS = _compile_inline_secret_patterns()


def redact_secrets(text: str) -> tuple[str, int]:
    """Scrub common secret/token/private-key patterns from text, returning `(redacted_text, n_redacted)`."""
    if not text:
        return text, 0
    redacted = str(text)
    total = 0
    for _kind, pat in _REDACT_PATTERNS:
        redacted, count = pat.subn("[REDACTED_SECRET]", redacted)
        total += count
    return redacted, total


def redact_secrets_in_obj(obj: object) -> tuple[object, int]:
    """Recursively redact secrets in strings nested inside dicts/lists, returning `(cleaned_obj, n_redacted)`."""
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, list):
        total = 0
        out_list: list[object] = []
        for item in obj:
            c_item, n = redact_secrets_in_obj(item)
            out_list.append(c_item)
            total += n
        return out_list, total
    if isinstance(obj, dict):
        total = 0
        out_dict: dict[object, object] = {}
        for k, v in obj.items():
            c_val, n = redact_secrets_in_obj(v)
            out_dict[k] = c_val
            total += n
        return out_dict, total
    return obj, 0


class InlineSecretScanner:
    """Fast chunk-level credential scanner supporting hard-blocking or redaction."""

    def __init__(self):
        self._patterns = _compile_inline_secret_patterns()

    def scan_chunk(self, text: str, policy: str = "block") -> tuple[bool, str, list[str]]:
        """Inspect text chunk. Under policy='block' returns (False, '', kinds); 'redact' replaces secrets."""
        matched: list[str] = []
        redacted = text
        for kind, pat in self._patterns:
            if pat.search(redacted):
                matched.append(kind)
                if policy == "redact":
                    redacted = pat.sub("[REDACTED_SECRET]", redacted)
        if not matched:
            return True, text, []
        if policy == "redact":
            return True, redacted, matched
        return False, "", matched
