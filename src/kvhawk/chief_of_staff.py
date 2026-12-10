"""KVHawk Chief-of-Staff Engine: Zero-PyTorch local repo brain for cloud coding CLIs.

Provides five core capabilities over a KVHawkWorkspace + persistent atomic store:
  1. brief()        - Grounded, disk-verified architectural briefs capped at <= max_tokens
  2. impact()       - Unified-diff + AST symbol/caller blast-radius & breaking-change detection
  3. select_tests() - Precision test selection mapping changed files/symbols/callers -> pytest cmd
  4. remember()     - Secret-redacted, atomic fsync+replace persistent repo invariants
  5. recall() / forget() - Cross-session invariant retrieval & removal
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .firewall import DEFAULT_SKIP_DIRS, redact_secrets

CHIEF_OF_STAFF_SCHEMA = "kvhawk.chief_of_staff.v1"
MEMORY_FILENAME = "memory_errata.json"
UP_STATE_FILENAME = "up_state.json"
MAX_BRIEF_SNIPPETS = 3
MAX_SNIPPET_LINES = 25

_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "done", "for", "from", "get", "got", "had",
    "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "just",
    "make", "may", "might", "more", "need", "no", "not", "of", "on", "or",
    "our", "out", "over", "should", "so", "some", "such", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "this", "to",
    "up", "use", "using", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "without", "would", "you", "your",
    "add", "change", "check", "code", "edit", "file", "files", "fix", "help",
    "implement", "look", "modify", "please", "refactor", "show", "task",
    "update", "want", "work", "write",
})

# Multi-language definition regexes for unified diff parsing
_DEF_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Python def / async def
    ("python_fn", re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)")),
    # Python class
    ("python_cls", re.compile(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^)]*)\))?\s*:")),
    # Rust fn
    ("rust_fn", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(([^)]*)\)")),
    # Rust struct/enum/trait
    ("rust_type", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)")),
    # Go func
    ("go_fn", re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)")),
    # TS/JS function
    ("ts_fn", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<[^>]*>)?\s*\(([^)]*)\)")),
    # TS/JS class
    ("ts_cls", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)")),
)

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BACKTICK_RE = re.compile(r"`([^`]+)`")
_PATH_TOKEN_RE = re.compile(r"\b(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]+\b")


def _estimate_tokens(text: str) -> int:
    """Deterministic fast token estimator (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _normalize_rel_path(path_str: str) -> str:
    s = str(path_str or "").strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    if s.startswith("a/") or s.startswith("b/"):
        s = s[2:]
    return s.lstrip("/")


def _normalize_params(raw_params: str | None) -> str:
    if raw_params is None:
        return ""
    return re.sub(r"\s+", " ", raw_params.strip())


def _is_test_file(rel_path: str) -> bool:
    norm = _normalize_rel_path(rel_path)
    name = Path(norm).name
    if norm.startswith("tests/") or "/tests/" in norm or norm.startswith("test/") or "/test/" in norm:
        return name.endswith((".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs"))
    return (
        name.startswith("test_") and name.endswith(".py")
        or name.endswith("_test.py")
        or name.endswith("_test.go")
        or name.endswith((".test.ts", ".spec.ts", ".test.js", ".spec.js"))
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON with flush + fsync + os.replace so partial writes never hit disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    tmp_name = f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp_path = path.parent / tmp_name
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        # Best-effort directory fsync on POSIX
        try:
            dir_fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _extract_task_candidates(task: str) -> tuple[list[str], list[str], list[str]]:
    """Extract (candidate_symbols, file_paths, keywords) from a natural-language task description."""
    symbols: list[str] = []
    seen_sym: set[str] = set()
    file_paths: list[str] = []
    seen_fp: set[str] = set()
    keywords: list[str] = []
    seen_kw: set[str] = set()

    def _add_sym(s: str) -> None:
        s_clean = s.strip().strip("().,:;\"'")
        if len(s_clean) >= 2 and s_clean.lower() not in _STOP_WORDS and s_clean not in seen_sym:
            seen_sym.add(s_clean)
            symbols.append(s_clean)

    # 1. Backticked identifiers/paths get highest priority
    for m in _BACKTICK_RE.finditer(task):
        tok = m.group(1).strip()
        if "/" in tok or tok.endswith((".py", ".rs", ".go", ".ts", ".js", ".c", ".h", ".md")):
            fp = _normalize_rel_path(tok)
            if fp and fp not in seen_fp:
                seen_fp.add(fp)
                file_paths.append(fp)
            stem = Path(fp).stem
            if stem:
                _add_sym(stem)
        else:
            # Handle dotted symbol like Class.method or module.func
            if "." in tok:
                for part in tok.split("."):
                    _add_sym(part)
            _add_sym(tok)

    # 2. Explicit relative file paths
    for m in _PATH_TOKEN_RE.finditer(task):
        fp = _normalize_rel_path(m.group(0))
        if fp and fp not in seen_fp:
            seen_fp.add(fp)
            file_paths.append(fp)

    # 3. Code-like identifiers (snake_case, CamelCase, SCREAMING_CASE)
    for m in _IDENT_RE.finditer(task):
        tok = m.group(0)
        low = tok.lower()
        if len(tok) < 2 or low in _STOP_WORDS:
            continue
        is_snake = "_" in tok
        is_camel = any(c.isupper() for c in tok[1:]) and any(c.islower() for c in tok)
        is_const = tok.isupper() and len(tok) >= 3
        if is_snake or is_camel or is_const:
            _add_sym(tok)
        if low not in seen_kw:
            seen_kw.add(low)
            keywords.append(low)

    return symbols[:12], file_paths[:8], keywords[:20]


def _parse_unified_diff(diff_text: str) -> dict[str, Any]:
    """Parse a unified diff into changed files, added/removed/modified defs, and breaking warnings."""
    changed_files: list[str] = []
    deleted_files: list[str] = []
    removed_defs: dict[str, dict[str, str]] = {}  # file -> {sym: params}
    added_defs: dict[str, dict[str, str]] = {}    # file -> {sym: params}
    all_symbols: list[str] = []
    seen_syms: set[str] = set()

    cur_old_file: str | None = None
    cur_file: str | None = None

    for raw_line in (diff_text or "").splitlines():
        if raw_line.startswith("--- "):
            path_part = raw_line[4:].split("\t", 1)[0].strip()
            cur_old_file = None if path_part == "/dev/null" else _normalize_rel_path(path_part)
            continue
        if raw_line.startswith("+++ "):
            path_part = raw_line[4:].split("\t", 1)[0].strip()
            if path_part == "/dev/null":
                if cur_old_file:
                    cur_file = cur_old_file
                    if cur_file not in changed_files:
                        changed_files.append(cur_file)
                    if cur_file not in deleted_files:
                        deleted_files.append(cur_file)
            else:
                cur_file = _normalize_rel_path(path_part)
                if cur_file and cur_file not in changed_files:
                    changed_files.append(cur_file)
            continue
        if raw_line.startswith("diff --git "):
            parts = raw_line.split()
            if len(parts) >= 4:
                b_path = _normalize_rel_path(parts[3])
                if b_path and b_path not in changed_files:
                    changed_files.append(b_path)
                cur_file = b_path
            continue
        if not cur_file:
            continue
        if raw_line.startswith("-") and not raw_line.startswith("---"):
            code = raw_line[1:]
            for _kind, pat in _DEF_PATTERNS:
                m = pat.match(code)
                if m:
                    sym = m.group(1)
                    params = _normalize_params(m.group(2) if m.lastindex and m.lastindex >= 2 else "")
                    removed_defs.setdefault(cur_file, {})[sym] = params
                    if sym not in seen_syms:
                        seen_syms.add(sym)
                        all_symbols.append(sym)
                    break
        elif raw_line.startswith("+") and not raw_line.startswith("+++"):
            code = raw_line[1:]
            for _kind, pat in _DEF_PATTERNS:
                m = pat.match(code)
                if m:
                    sym = m.group(1)
                    params = _normalize_params(m.group(2) if m.lastindex and m.lastindex >= 2 else "")
                    added_defs.setdefault(cur_file, {})[sym] = params
                    if sym not in seen_syms:
                        seen_syms.add(sym)
                        all_symbols.append(sym)
                    break

    breaking_warnings: list[str] = []
    removed_symbols: list[str] = []
    signature_changed_symbols: list[str] = []

    for df in deleted_files:
        breaking_warnings.append(f"File '{df}' deleted")

    for fpath in changed_files:
        rem = removed_defs.get(fpath, {})
        add = added_defs.get(fpath, {})
        newly_added = [s for s in add if s not in rem]
        for sym, old_params in rem.items():
            if sym not in add:
                removed_symbols.append(sym)
                if newly_added:
                    repl = ", ".join(newly_added[:3])
                    breaking_warnings.append(
                        f"Breaking: symbol '{sym}' removed/renamed in {fpath} (added: {repl})"
                    )
                else:
                    breaking_warnings.append(
                        f"Breaking: symbol '{sym}' removed in {fpath}"
                    )
            else:
                new_params = add[sym]
                if old_params != new_params:
                    signature_changed_symbols.append(sym)
                    breaking_warnings.append(
                        f"Breaking: signature changed for '{sym}' in {fpath}: ({old_params}) -> ({new_params})"
                    )

    return {
        "changed_files": changed_files,
        "deleted_files": deleted_files,
        "symbols": all_symbols,
        "removed_symbols": removed_symbols,
        "signature_changed_symbols": signature_changed_symbols,
        "breaking_warnings": breaking_warnings,
    }


class ChiefOfStaffEngine:
    """Zero-PyTorch local Chief-of-Staff engine backed by KVHawkWorkspace + atomic JSON errata store."""

    def __init__(
        self,
        workspace: Any,
        repo_root: str | Path | None = None,
        store_dir: str | Path | None = None,
    ):
        self.workspace = workspace
        self._lock = threading.RLock()

        resolved_root: Path | None = None
        if repo_root is not None:
            resolved_root = Path(repo_root).expanduser().resolve()
        else:
            ws_root = getattr(workspace, "repo_path", None) or getattr(workspace, "workspace_root", None)
            if ws_root is not None:
                resolved_root = Path(ws_root).expanduser().resolve()
        self.repo_root: Path | None = resolved_root

        resolved_store: Path
        if store_dir is not None:
            resolved_store = Path(store_dir).expanduser().resolve()
        else:
            ws_persist = getattr(workspace, "_persist_dir", None)
            if ws_persist is not None:
                resolved_store = Path(ws_persist).expanduser().resolve()
            elif self.repo_root is not None and self.repo_root.exists():
                resolved_store = (self.repo_root / ".kvhawk").resolve()
            else:
                resolved_store = (Path(tempfile.gettempdir()) / "kvhawk_chief_of_staff").resolve()
        self.store_dir: Path = resolved_store
        self._memory_path: Path = self.store_dir / MEMORY_FILENAME
        self._session_seen_hashes: dict[str, dict[str, str]] = {}

    # ------------------------------------------------------------------
    # Persistent Repo Memory: remember / recall / forget
    # ------------------------------------------------------------------

    def _load_memory_entries(self) -> dict[str, dict[str, Any]]:
        if not self._memory_path.is_file():
            return {}
        try:
            raw = json.loads(self._memory_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        entries = raw.get("entries") if isinstance(raw, dict) else None
        if not isinstance(entries, dict):
            return {}
        return {str(k): dict(v) for k, v in entries.items() if isinstance(v, dict)}

    def _save_memory_entries(self, entries: dict[str, dict[str, Any]]) -> None:
        payload = {
            "schema": CHIEF_OF_STAFF_SCHEMA,
            "updated_at": round(time.time(), 3),
            "repo_root": str(self.repo_root) if self.repo_root else None,
            "entries": entries,
        }
        _atomic_write_json(self._memory_path, payload)

    def remember(
        self,
        fact: str,
        tags: list[str] | None = None,
        key: str | None = None,
    ) -> dict[str, Any]:
        """Persist a durable institutional repo invariant atomically with inline secret redaction."""
        raw_fact = str(fact or "").strip()
        if not raw_fact:
            raise ValueError("remember() requires a non-empty 'fact' string")

        redacted_fact, total_redacted = redact_secrets(raw_fact)

        norm_tags: list[str] = []
        seen_tags: set[str] = set()
        for t in tags or ():
            t_clean, n_t = redact_secrets(str(t).strip())
            total_redacted += n_t
            t_low = t_clean.lower()
            if t_low and t_low not in seen_tags:
                seen_tags.add(t_low)
                norm_tags.append(t_low)

        if key is not None and str(key).strip():
            entry_key, n_k = redact_secrets(str(key).strip())
            total_redacted += n_k
        else:
            digest = hashlib.sha256(redacted_fact.encode("utf-8")).hexdigest()[:12]
            entry_key = f"mem_{digest}"

        now = round(time.time(), 3)
        with self._lock:
            entries = self._load_memory_entries()
            prev = entries.get(entry_key)
            created_at = float(prev.get("created_at", now)) if isinstance(prev, dict) else now
            entries[entry_key] = {
                "key": entry_key,
                "fact": redacted_fact,
                "tags": norm_tags,
                "created_at": created_at,
                "updated_at": now,
                "secrets_redacted": int(total_redacted),
            }
            self._save_memory_entries(entries)
            total_entries = len(entries)

        return {
            "ok": True,
            "key": entry_key,
            "fact": redacted_fact,
            "tags": norm_tags,
            "secrets_redacted": int(total_redacted),
            "store_path": str(self._memory_path),
            "total_entries": total_entries,
        }

    def recall(
        self,
        query: str = "",
        tags: list[str] | None = None,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Recall persisted repo invariants matching optional query and/or tags."""
        q_str = str(query or "").strip()
        q_low = q_str.lower()
        q_tokens = [
            tok.lower()
            for tok in _IDENT_RE.findall(q_str)
            if len(tok) >= 2 and tok.lower() not in _STOP_WORDS
        ]
        filter_tags = [str(t).strip().lower() for t in (tags or ()) if str(t).strip()]
        filter_tag_set = set(filter_tags)
        k_cap = max(1, int(top_k))

        with self._lock:
            entries = self._load_memory_entries()

        candidates: list[tuple[float, float, dict[str, Any]]] = []
        for entry in entries.values():
            e_tags = [str(t).lower() for t in (entry.get("tags") or ())]
            if filter_tag_set and not (filter_tag_set & set(e_tags)):
                continue
            updated = float(entry.get("updated_at", 0.0))
            if not q_str:
                candidates.append((1.0, updated, entry))
                continue

            haystack = f"{entry.get('key', '')} {entry.get('fact', '')} {' '.join(e_tags)}".lower()
            hay_tokens = set(_IDENT_RE.findall(haystack))
            score = 0.0
            if q_low in haystack:
                score += 5.0
            if q_tokens:
                overlap = sum(1 for tok in q_tokens if tok in hay_tokens or tok in haystack)
                if overlap > 0:
                    score += overlap * 1.5 + (overlap / len(q_tokens)) * 2.0
            if score > 0.0:
                candidates.append((score, updated, entry))

        candidates.sort(key=lambda item: (-item[0], -item[1], str(item[2].get("key", ""))))
        matches = [
            {
                "key": str(e.get("key", "")),
                "fact": str(e.get("fact", "")),
                "tags": list(e.get("tags") or []),
                "score": round(sc, 3),
                "updated_at": e.get("updated_at"),
            }
            for sc, _upd, e in candidates[:k_cap]
        ]

        return {
            "ok": True,
            "query": q_str,
            "tags": filter_tags,
            "matches": matches,
            "n_matches": len(matches),
            "total_entries": len(entries),
            "store_path": str(self._memory_path),
        }

    def forget(self, key: str) -> dict[str, Any]:
        """Delete a persisted repo invariant by key atomically."""
        k_clean = str(key or "").strip()
        if not k_clean:
            raise ValueError("forget() requires a non-empty 'key'")
        with self._lock:
            entries = self._load_memory_entries()
            existed = k_clean in entries
            if existed:
                del entries[k_clean]
                self._save_memory_entries(entries)
            total_entries = len(entries)
        return {
            "ok": True,
            "key": k_clean,
            "removed": existed,
            "total_entries": total_entries,
            "store_path": str(self._memory_path),
        }

    # ------------------------------------------------------------------
    # Disk reading & citation verification helpers
    # ------------------------------------------------------------------

    def _read_disk_lines(self, rel_path: str, cache: dict[str, list[str] | None]) -> list[str] | None:
        norm = _normalize_rel_path(rel_path)
        if norm in cache:
            return cache[norm]
        if self.repo_root is None:
            cache[norm] = None
            return None
        abs_p = (self.repo_root / norm).resolve()
        try:
            # Ensure path stays inside repo_root
            abs_p.relative_to(self.repo_root)
        except ValueError:
            cache[norm] = None
            return None
        if not abs_p.is_file():
            cache[norm] = None
            return None
        try:
            lines = abs_p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = None
        cache[norm] = lines
        return lines

    def _verify_citation(
        self,
        rel_path: str,
        start_line: int,
        end_line: int,
        symbol: str,
        snippet_text: str,
        disk_cache: dict[str, list[str] | None],
    ) -> tuple[dict[str, Any], str]:
        """Verify file:start_line-end_line against the real file on disk and return (citation, excerpt)."""
        norm = _normalize_rel_path(rel_path)
        lines = self._read_disk_lines(norm, disk_cache)
        s_line = max(1, int(start_line or 1))
        e_line = max(s_line, int(end_line or s_line))
        sym_clean = str(symbol or "").strip()

        if lines is None or not lines:
            return (
                {
                    "file": norm,
                    "start_line": s_line,
                    "end_line": e_line,
                    "symbol": sym_clean,
                    "verified": False,
                },
                "",
            )

        n_lines = len(lines)
        if s_line > n_lines:
            return (
                {
                    "file": norm,
                    "start_line": s_line,
                    "end_line": min(e_line, n_lines),
                    "symbol": sym_clean,
                    "verified": False,
                },
                "",
            )
        e_line = min(e_line, n_lines)
        span_lines = lines[s_line - 1 : e_line]
        span_joined = "\n".join(span_lines)

        verified = False
        if sym_clean and sym_clean in span_joined:
            verified = True
        elif snippet_text:
            # Check that at least one substantive line from the indexed snippet exists in the real disk span
            snip_lines = [
                ln.strip()
                for ln in snippet_text.splitlines()
                if ln.strip() and not ln.strip().startswith("/* === FILE:")
            ]
            if not snip_lines:
                verified = True
            else:
                verified = any(sl in span_joined for sl in snip_lines[:6])
        else:
            verified = True

        # Pick a crisp single-line verified excerpt from disk
        excerpt = ""
        for ln in span_lines:
            stripped = ln.strip()
            if stripped and (not sym_clean or sym_clean in stripped):
                excerpt = stripped[:120]
                break
        if not excerpt and span_lines:
            for ln in span_lines:
                if ln.strip():
                    excerpt = ln.strip()[:120]
                    break

        return (
            {
                "file": norm,
                "start_line": s_line,
                "end_line": e_line,
                "symbol": sym_clean,
                "verified": verified,
            },
            excerpt,
        )

    # ------------------------------------------------------------------
    # 1. brief() + up_state.json auto-discovery + edit-ready snippets
    # ------------------------------------------------------------------

    def discover_up_url(self, timeout_s: float = 0.5) -> str | None:
        """Auto-discover a live `kvhawk up` daemon URL from `up_state.json` if healthy."""
        candidates: list[Path] = []
        seen_paths: set[Path] = set()
        for p in (
            self.store_dir / UP_STATE_FILENAME,
            (self.repo_root / ".kvhawk" / UP_STATE_FILENAME) if self.repo_root is not None else None,
        ):
            if p is None:
                continue
            rp = p.resolve()
            if rp not in seen_paths:
                seen_paths.add(rp)
                candidates.append(rp)

        for state_path in candidates:
            if not state_path.is_file():
                continue
            try:
                raw = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(raw, dict):
                continue
            status_val = str(raw.get("status") or "").strip().lower()
            if status_val in ("stopped", "dead", "error", "offline"):
                continue

            base_url = raw.get("base_url")
            if not base_url and isinstance(raw.get("endpoints"), dict):
                base_url = raw["endpoints"].get("base_url")
            if not base_url and raw.get("host") and raw.get("port"):
                base_url = f"http://{raw['host']}:{int(raw['port'])}"
            if not base_url or not isinstance(base_url, str):
                continue
            base_url = base_url.strip().rstrip("/")
            if not base_url.startswith(("http://", "https://")):
                continue

            parsed = urlsplit(base_url)
            if not parsed.hostname:
                continue
            origin = f"{parsed.scheme}://{parsed.netloc}"
            health_url = f"{origin}/health"
            req = urllib.request.Request(health_url, headers={"Accept": "application/json"}, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                    if int(resp.status) != 200:
                        continue
                    body = resp.read().decode("utf-8", errors="replace").strip()
                    if body:
                        try:
                            hdata = json.loads(body)
                            if isinstance(hdata, dict):
                                if hdata.get("ok") is False:
                                    continue
                                hst = str(hdata.get("status") or "").strip().lower()
                                if hst in ("error", "unhealthy", "down", "stopped"):
                                    continue
                        except ValueError:
                            pass
                    return base_url
            except (urllib.error.URLError, OSError, ValueError, TimeoutError):
                continue
        return None

    def _polish_summary_upstream(self, upstream_url: str, task: str, draft_summary: str) -> str | None:
        """Optionally ask local `kvhawk up` /v1/chat/completions to polish a 3-line summary."""
        base = upstream_url.rstrip("/")
        if base.endswith("/v1/chat/completions"):
            url = base
        elif base.endswith("/v1"):
            url = f"{base}/chat/completions"
        else:
            url = f"{base}/v1/chat/completions"
        payload = {
            "model": "local",
            "max_tokens": 96,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Compress the following ground-truth code brief into 3 crisp architectural lines. "
                        "Keep exact file:line citations verbatim; do not invent paths or line numbers."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Task: {task}\n\nVerified context:\n{draft_summary}",
                },
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if int(resp.status) != 200:
                    return None
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or {}
                txt = str(msg.get("content") or "").strip()
                if txt:
                    return txt
        except (urllib.error.URLError, OSError, ValueError, KeyError, TimeoutError):
            return None
        return None

    def _extract_verbatim_snippet_lines(
        self,
        cit: dict[str, Any],
        hit: dict[str, Any],
        disk_cache: dict[str, list[str] | None],
        max_lines: int = MAX_SNIPPET_LINES,
    ) -> tuple[list[str], int, int]:
        """Return (numbered_lines, start_line, end_line) capped at <= max_lines."""
        rp = cit["file"]
        s_line = max(1, int(cit.get("start_line") or 1))
        e_line = max(s_line, int(cit.get("end_line") or s_line))
        disk_lines = self._read_disk_lines(rp, disk_cache)

        raw_slice: list[str] = []
        if disk_lines and cit.get("verified"):
            n_lines = len(disk_lines)
            if s_line <= n_lines:
                eff_end = min(e_line, n_lines, s_line + max_lines - 1)
                raw_slice = disk_lines[s_line - 1 : eff_end]
                e_line = eff_end
        elif hit.get("text"):
            # Fallback for virtual .kvlayer blocks committed from an external source_dir
            hit_lines = [
                ln for ln in str(hit["text"]).splitlines()
                if not ln.strip().startswith("/* === FILE:")
            ]
            raw_slice = hit_lines[:max_lines]
            e_line = s_line + max(0, len(raw_slice) - 1)
        elif disk_lines and s_line <= len(disk_lines):
            eff_end = min(e_line, len(disk_lines), s_line + max_lines - 1)
            raw_slice = disk_lines[s_line - 1 : eff_end]
            e_line = eff_end

        numbered = [f"{s_line + idx}: {ln}" for idx, ln in enumerate(raw_slice)]
        return numbered, s_line, e_line

    def brief(
        self,
        task: str,
        max_tokens: int = 600,
        top_k: int = 8,
        upstream_local_url: str | None = None,
        include_snippets: bool = True,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Compile a tight, disk-verified architectural brief capped at <= max_tokens."""
        t0 = time.perf_counter()
        task_str = str(task or "").strip()
        if not task_str:
            raise ValueError("brief() requires a non-empty 'task' string")
        budget = max(64, int(max_tokens))
        k_cap = max(1, int(top_k))
        sid = str(session_id).strip() if session_id is not None and str(session_id).strip() else None

        cand_syms, cand_files, _keywords = _extract_task_candidates(task_str)
        disk_cache: dict[str, list[str] | None] = {}

        # Gather hits from find_symbol + search
        raw_hits: list[dict[str, Any]] = []
        seen_hit_keys: set[tuple[str, int, int]] = set()

        def _add_hit(h: dict[str, Any], bonus: float = 0.0) -> None:
            rp = _normalize_rel_path(h.get("rel_path") or h.get("file") or "")
            if not rp:
                return
            ls = int(h.get("line_start") or 1)
            le = int(h.get("line_end") or ls)
            hk = (rp, ls, le)
            if hk in seen_hit_keys:
                return
            seen_hit_keys.add(hk)
            item = dict(h)
            item["rel_path"] = rp
            item["_rank_score"] = float(h.get("score") or 0.0) + bonus
            raw_hits.append(item)

        server_file_baselines: dict[str, int] = {}

        def _record_server_baselines(resp_obj: Any) -> None:
            if not isinstance(resp_obj, dict):
                return
            fb = resp_obj.get("file_baseline_tokens_est")
            if isinstance(fb, dict):
                for k, v in fb.items():
                    nk = _normalize_rel_path(str(k))
                    if nk and isinstance(v, (int, float)) and int(v) > 0:
                        server_file_baselines[nk] = max(server_file_baselines.get(nk, 0), int(v))
            for h_item in (resp_obj.get("hits") or ()):
                if isinstance(h_item, dict):
                    hrp = _normalize_rel_path(h_item.get("rel_path") or h_item.get("file") or "")
                    hfb = h_item.get("file_baseline_tokens_est")
                    if hrp and isinstance(hfb, (int, float)) and int(hfb) > 0:
                        server_file_baselines[hrp] = max(server_file_baselines.get(hrp, 0), int(hfb))

        if hasattr(self.workspace, "find_symbol"):
            for sym in cand_syms[:6]:
                try:
                    fs_res = self.workspace.find_symbol(sym, top_k=3)
                    _record_server_baselines(fs_res)
                    for h in (fs_res.get("hits") or []):
                        _add_hit(h, bonus=5.0)
                except Exception:
                    pass

        try:
            if hasattr(self.workspace, "search"):
                sr = self.workspace.search(task_str, top_k=k_cap, expand_graph=True)
            else:
                sr = self.workspace.locate(task_str, top_k=k_cap, expand_graph=True)
            _record_server_baselines(sr)
            for h in (sr.get("hits") or []):
                _add_hit(h, bonus=1.0)
        except Exception:
            pass

        # If explicit file paths were mentioned in the task, boost any hits from those files
        if cand_files:
            cf_set = set(cand_files)
            for h in raw_hits:
                if h["rel_path"] in cf_set:
                    h["_rank_score"] += 4.0

        raw_hits.sort(key=lambda h: -float(h.get("_rank_score", 0.0)))
        selected_hits = raw_hits[:k_cap]

        # Verify every citation against real files on disk
        citations: list[dict[str, Any]] = []
        citation_excerpts: list[tuple[dict[str, Any], str]] = []
        top_symbols_found: list[str] = []
        seen_top_syms: set[str] = set()
        cited_files: list[str] = []
        seen_cited_files: set[str] = set()

        for h in selected_hits:
            rp = h["rel_path"]
            sym = str(h.get("symbol_name") or "").strip()
            cit, excerpt = self._verify_citation(
                rel_path=rp,
                start_line=int(h.get("line_start") or 1),
                end_line=int(h.get("line_end") or h.get("line_start") or 1),
                symbol=sym,
                snippet_text=str(h.get("text") or ""),
                disk_cache=disk_cache,
            )
            citations.append(cit)
            citation_excerpts.append((cit, excerpt))
            if rp not in seen_cited_files:
                seen_cited_files.add(rp)
                cited_files.append(rp)
            if sym and sym not in seen_top_syms:
                seen_top_syms.add(sym)
                top_symbols_found.append(sym)

        # Compute inbound callers for top symbols via graph_neighbors
        callers: list[dict[str, Any]] = []
        seen_callers: set[tuple[str, str, str]] = set()
        caller_targets = (top_symbols_found + cand_syms)[:4]
        if hasattr(self.workspace, "graph_neighbors"):
            for sym in caller_targets:
                try:
                    gn = self.workspace.graph_neighbors(symbol=sym, direction="in", depth=1, max_nodes=8)
                except Exception:
                    continue
                for edge in (gn.get("edges") or []):
                    c_file = _normalize_rel_path(edge.get("from_file") or "")
                    c_sym = str(edge.get("from_symbol") or "").strip()
                    t_sym = str(edge.get("to_symbol") or sym).strip()
                    ck = (c_file, c_sym, t_sym)
                    if c_file and ck not in seen_callers:
                        seen_callers.add(ck)
                        callers.append({
                            "file": c_file,
                            "symbol": c_sym,
                            "callee_symbol": t_sym,
                            "edge_type": str(edge.get("type") or "calls"),
                        })
                for nbr in (gn.get("neighbors") or []):
                    c_file = _normalize_rel_path(nbr.get("rel_path") or "")
                    c_sym = str(nbr.get("symbol_name") or "").strip()
                    ck = (c_file, c_sym, sym)
                    if c_file and ck not in seen_callers:
                        seen_callers.add(ck)
                        callers.append({
                            "file": c_file,
                            "symbol": c_sym,
                            "line_start": int(nbr.get("line_start") or 1),
                            "callee_symbol": sym,
                            "edge_type": "caller",
                        })
                if len(callers) >= 8:
                    break

        # Recall persistent repo invariants relevant to task (plus symbols/files found)
        recall_res = self.recall(task_str, top_k=6)
        recalled_invariants = list(recall_res.get("matches") or [])
        if len(recalled_invariants) < 3:
            # Also query by discovered symbols/filenames so architectural invariants surface reliably
            extra_q = " ".join(top_symbols_found[:4] + [Path(f).stem for f in cited_files[:4]])
            if extra_q.strip():
                extra_rec = self.recall(extra_q, top_k=6)
                seen_keys = {m["key"] for m in recalled_invariants}
                for m in (extra_rec.get("matches") or []):
                    if m["key"] not in seen_keys:
                        seen_keys.add(m["key"])
                        recalled_invariants.append(m)
            # If still empty and store has general invariants, include up to 2 most recent
            if not recalled_invariants:
                all_rec = self.recall("", top_k=2)
                recalled_invariants.extend(all_rec.get("matches") or [])
        recalled_invariants = recalled_invariants[:6]

        # Compute tokens_full_files from full disk contents of all unique cited files (and top caller files)
        tokens_full_files = 0
        counted_files: set[str] = set()
        for fp in cited_files:
            if fp in counted_files:
                continue
            counted_files.add(fp)
            lines = self._read_disk_lines(fp, disk_cache)
            if lines is not None:
                tokens_full_files += _estimate_tokens("\n".join(lines))
            elif fp in server_file_baselines:
                tokens_full_files += server_file_baselines[fp]
            elif hasattr(self.workspace, "_req") and hasattr(self.workspace, "read_file_span"):
                try:
                    rd_probe = self.workspace.read_file_span(fp, line_start=1, line_end=1)
                    probe_base = int((rd_probe or {}).get("baseline_tokens_est") or 0)
                    if probe_base > 0:
                        server_file_baselines[fp] = probe_base
                        tokens_full_files += probe_base
                except Exception:
                    pass

        # Build structured, budget-capped architectural brief
        # Put TASK and recalled INVARIANTS first so durable repo rules are never truncated under tight max_tokens
        lines_out: list[str] = [f"TASK: {task_str}"]
        if recalled_invariants:
            lines_out.append("INVARIANTS:")
            for inv in recalled_invariants:
                lines_out.append(f"- [{inv['key']}] {inv['fact']}")
        if citation_excerpts:
            lines_out.append("CITATIONS:")
            for cit, excerpt in citation_excerpts:
                sym_part = f" ({cit['symbol']})" if cit["symbol"] else ""
                v_tag = "ok" if cit["verified"] else "unverified"
                ex_part = f" | {excerpt}" if excerpt else ""
                lines_out.append(
                    f"- {cit['file']}:{cit['start_line']}-{cit['end_line']}{sym_part} [{v_tag}]{ex_part}"
                )
        if callers:
            lines_out.append("CALLERS:")
            for c in callers[:6]:
                c_sym = c.get("symbol") or "<module>"
                lines_out.append(f"- {c['file']}::{c_sym} -> {c['callee_symbol']}")

        # Build edit-ready verbatim snippets for top citations (capped at <=25 lines each)
        # with optional per-session content-hash delta tracking
        snippets: list[dict[str, Any]] = []
        n_snippets_skipped = 0
        if include_snippets and citations:
            with self._lock:
                sess_map = self._session_seen_hashes.setdefault(sid, {}) if sid else None
                for cit, hit in zip(citations[:MAX_BRIEF_SNIPPETS], selected_hits[:MAX_BRIEF_SNIPPETS]):
                    numbered_lines, s_ln, e_ln = self._extract_verbatim_snippet_lines(
                        cit, hit, disk_cache, max_lines=MAX_SNIPPET_LINES
                    )
                    if not numbered_lines:
                        continue
                    snip_text = "\n".join(numbered_lines)
                    content_hash = hashlib.sha256(snip_text.encode("utf-8")).hexdigest()[:16]
                    sym_key = cit.get("symbol") or f"L{s_ln}"
                    block_key = f"{cit['file']}::{sym_key}"

                    if sess_map is not None:
                        prev_hash = sess_map.get(block_key)
                        if prev_hash == content_hash:
                            n_snippets_skipped += 1
                            snippets.append({
                                "file": cit["file"],
                                "start_line": s_ln,
                                "end_line": e_ln,
                                "symbol": cit["symbol"],
                                "content_hash": content_hash,
                                "status": "unchanged_since_prev_turn",
                                "ref": f"{cit['file']}:{s_ln}-{e_ln} ({cit['symbol'] or 'block'}) unchanged_since_prev_turn",
                            })
                            continue
                        sess_map[block_key] = content_hash
                        status_tag = "updated" if prev_hash is not None else "fresh"
                    else:
                        status_tag = "fresh"

                    snippets.append({
                        "file": cit["file"],
                        "start_line": s_ln,
                        "end_line": e_ln,
                        "symbol": cit["symbol"],
                        "content_hash": content_hash,
                        "status": status_tag,
                        "n_lines": len(numbered_lines),
                        "text": snip_text,
                    })

        summary = "\n".join(lines_out)
        synthesis_mode = "deterministic_cpu"

        # Optional upstream local LLM polish (strictly fallback-safe):
        # explicit arg -> KVHAWK_UP_URL env -> auto-discovered up_state.json
        up_url = upstream_local_url or os.environ.get("KVHAWK_UP_URL") or self.discover_up_url()
        if up_url and str(up_url).strip():
            polished = self._polish_summary_upstream(str(up_url).strip(), task_str, summary)
            if polished:
                summary = polished
                synthesis_mode = "upstream_local_llm"

        # Enforce hard <= max_tokens budget
        max_chars = budget * 4
        if len(summary) > max_chars:
            # Trim line-by-line from the bottom while preserving TASK + INVARIANTS if possible
            trimmed_lines: list[str] = []
            used = 0
            for ln in summary.splitlines():
                add_len = len(ln) + (1 if trimmed_lines else 0)
                if used + add_len <= max_chars - 4:
                    trimmed_lines.append(ln)
                    used += add_len
                else:
                    break
            if trimmed_lines:
                summary = "\n".join(trimmed_lines)
            else:
                summary = summary[: max(1, max_chars - 3)] + "..."
        if _estimate_tokens(summary) > budget:
            summary = summary[: max(1, budget * 4 - 3)]

        tokens_brief = _estimate_tokens(summary)
        if tokens_full_files > 0:
            token_savings_pct: float | None = round(max(0.0, (1.0 - (tokens_brief / tokens_full_files)) * 100.0), 2)
        else:
            token_savings_pct = None

        return {
            "ok": True,
            "task": task_str,
            "summary": summary,
            "context_packet": summary,
            "citations": citations,
            "snippets": snippets,
            "include_snippets": bool(include_snippets),
            "session_id": sid,
            "n_snippets_skipped_unchanged": n_snippets_skipped,
            "callers": callers,
            "recalled_invariants": recalled_invariants,
            "tokens_brief": tokens_brief,
            "tokens_full_files": tokens_full_files,
            "token_savings_pct": token_savings_pct,
            "max_tokens": budget,
            "synthesis_mode": synthesis_mode,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # ------------------------------------------------------------------
    # 2. impact()
    # ------------------------------------------------------------------

    def impact(
        self,
        symbols: list[str] | None = None,
        changed_files: list[str] | None = None,
        diff_text: str | None = None,
    ) -> dict[str, Any]:
        """Compute cross-file callers, affected files, breaking-change warnings, and risk level."""
        t0 = time.perf_counter()

        target_files: list[str] = []
        seen_files: set[str] = set()
        target_symbols: list[str] = []
        seen_syms: set[str] = set()
        breaking_warnings: list[str] = []
        removed_or_changed_syms: set[str] = set()

        for f in changed_files or ():
            nf = _normalize_rel_path(f)
            if nf and nf not in seen_files:
                seen_files.add(nf)
                target_files.append(nf)

        for s in symbols or ():
            sc = str(s or "").strip()
            if sc and sc not in seen_syms:
                seen_syms.add(sc)
                target_symbols.append(sc)

        if diff_text:
            parsed = _parse_unified_diff(diff_text)
            for f in parsed["changed_files"]:
                if f not in seen_files:
                    seen_files.add(f)
                    target_files.append(f)
            for s in parsed["symbols"]:
                if s not in seen_syms:
                    seen_syms.add(s)
                    target_symbols.append(s)
            breaking_warnings.extend(parsed["breaking_warnings"])
            removed_or_changed_syms.update(parsed["removed_symbols"])
            removed_or_changed_syms.update(parsed["signature_changed_symbols"])

        # Discover symbols defined inside changed_files via workspace impact_analysis / file_to_bids
        direct_callers: list[dict[str, Any]] = []
        seen_caller_keys: set[tuple[str, str, int, str]] = set()
        affected_files_set: set[str] = set()

        def _record_caller(c_file: str, c_sym: str, line_start: int, callee: str, via: str) -> None:
            nf = _normalize_rel_path(c_file)
            if not nf:
                return
            cs = str(c_sym or "").strip()
            ls = int(line_start or 1)
            ck = (nf, cs, ls, callee)
            if ck in seen_caller_keys:
                return
            seen_caller_keys.add(ck)
            direct_callers.append({
                "file": nf,
                "symbol": cs,
                "line_start": ls,
                "callee_symbol": callee,
                "via": via,
            })
            if nf not in seen_files:
                affected_files_set.add(nf)

        # 1. File-level inbound traversal via workspace.impact_analysis + graph_neighbors
        if target_files:
            if hasattr(self.workspace, "impact_analysis"):
                try:
                    ws_imp = self.workspace.impact_analysis(changed_files=target_files, depth=2, max_nodes=48)
                    for sym in (ws_imp.get("changed_symbols") or []):
                        if sym and sym not in seen_syms:
                            seen_syms.add(sym)
                            target_symbols.append(sym)
                    for imp_f in (ws_imp.get("impacted_files") or []):
                        nf = _normalize_rel_path(imp_f)
                        if nf and nf not in seen_files:
                            affected_files_set.add(nf)
                    for edge in (ws_imp.get("edges") or []):
                        cf = _normalize_rel_path(edge.get("caller_file") or "")
                        if cf and cf not in seen_files:
                            _record_caller(
                                cf,
                                str(edge.get("caller_symbol") or ""),
                                1,
                                str(edge.get("callee_symbol") or ""),
                                str(edge.get("type") or "graph"),
                            )
                except Exception:
                    pass

            if hasattr(self.workspace, "graph_neighbors"):
                for tf in target_files:
                    try:
                        gn = self.workspace.graph_neighbors(rel_path=tf, direction="in", depth=2, max_nodes=32)
                    except Exception:
                        continue
                    for nbr in (gn.get("neighbors") or []):
                        nf = _normalize_rel_path(nbr.get("rel_path") or "")
                        if nf and nf not in seen_files:
                            _record_caller(
                                nf,
                                str(nbr.get("symbol_name") or ""),
                                int(nbr.get("line_start") or 1),
                                Path(tf).stem,
                                "file_graph_in",
                            )

        # 2. Symbol-level inbound graph + lexical reference search (catches dynamic calls & aliases)
        for sym in target_symbols:
            if hasattr(self.workspace, "graph_neighbors"):
                try:
                    gn = self.workspace.graph_neighbors(symbol=sym, direction="in", depth=2, max_nodes=32)
                    for edge in (gn.get("edges") or []):
                        cf = _normalize_rel_path(edge.get("from_file") or "")
                        if cf and (cf not in seen_files or str(edge.get("from_symbol") or "") != sym):
                            _record_caller(
                                cf,
                                str(edge.get("from_symbol") or ""),
                                1,
                                str(edge.get("to_symbol") or sym),
                                str(edge.get("type") or "symbol_graph_in"),
                            )
                    for nbr in (gn.get("neighbors") or []):
                        cf = _normalize_rel_path(nbr.get("rel_path") or "")
                        cs = str(nbr.get("symbol_name") or "")
                        if cf and (cf not in seen_files or cs != sym):
                            _record_caller(
                                cf,
                                cs,
                                int(nbr.get("line_start") or 1),
                                sym,
                                "symbol_graph_in",
                            )
                except Exception:
                    pass

            # Lexical search fallback for cross-file call sites
            try:
                loc = self.workspace.locate(sym, top_k=16, expand_graph=False, include_tests=True)
                sym_word_re = re.compile(rf"\b{re.escape(sym)}\b")
                for hit in (loc.get("hits") or []):
                    hf = _normalize_rel_path(hit.get("rel_path") or "")
                    hs = str(hit.get("symbol_name") or "")
                    htext = str(hit.get("text") or "")
                    if not hf or not sym_word_re.search(htext):
                        continue
                    # Skip the definition itself in changed_files
                    if hf in seen_files and hs == sym:
                        continue
                    # Skip pure definition line in same file if no other call
                    if hf in seen_files and f"def {sym}(" in htext and htext.count(sym) == 1:
                        continue
                    _record_caller(
                        hf,
                        hs,
                        int(hit.get("line_start") or 1),
                        sym,
                        "lexical_ref",
                    )
            except Exception:
                pass

        # Enrich breaking warnings with external caller impact count
        if removed_or_changed_syms and direct_callers:
            for bsym in sorted(removed_or_changed_syms):
                ext_callers = sorted({
                    c["file"] for c in direct_callers
                    if c["callee_symbol"] == bsym and c["file"] not in seen_files
                })
                if ext_callers:
                    breaking_warnings.append(
                        f"Caller breakage: '{bsym}' is referenced by {len(ext_callers)} file(s): {', '.join(ext_callers[:5])}"
                    )

        affected_files = sorted(affected_files_set)

        # Risk level classification
        if (
            (breaking_warnings and (len(direct_callers) > 0 or len(affected_files) >= 1))
            or len(affected_files) >= 8
            or len(direct_callers) >= 10
        ):
            risk_level = "high"
        elif breaking_warnings or len(affected_files) >= 2 or len(direct_callers) >= 3:
            risk_level = "medium"
        else:
            risk_level = "low"

        return {
            "ok": True,
            "changed_files": target_files,
            "symbols": target_symbols,
            "direct_callers": direct_callers,
            "affected_files": affected_files,
            "breaking_warnings": breaking_warnings,
            "risk_level": risk_level,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # ------------------------------------------------------------------
    # 3. select_tests()
    # ------------------------------------------------------------------

    def _discover_test_files(self) -> list[str]:
        found: set[str] = set()
        # 1. From workspace index
        f2b = getattr(self.workspace, "file_to_bids", None)
        if isinstance(f2b, dict):
            for rel in f2b.keys():
                if _is_test_file(rel):
                    found.add(_normalize_rel_path(rel))

        # 2. Walk repo_root/tests (and top-level test_*.py) on disk
        if self.repo_root is not None and self.repo_root.is_dir():
            for sub in ("tests", "test"):
                tdir = self.repo_root / sub
                if tdir.is_dir():
                    for root_d, dirs, files in os.walk(tdir):
                        dirs[:] = [d for d in dirs if d not in DEFAULT_SKIP_DIRS]
                        for fn in files:
                            rel = _normalize_rel_path(str((Path(root_d) / fn).relative_to(self.repo_root)))
                            if _is_test_file(rel):
                                found.add(rel)
            try:
                for entry in self.repo_root.iterdir():
                    if entry.is_file() and _is_test_file(entry.name):
                        found.add(entry.name)
            except OSError:
                pass
        return sorted(found)

    def _module_tokens_from_file(self, rel_path: str) -> tuple[str, list[str]]:
        """Derive (stem, dotted_import_candidates) from a source file path like 'src/kvhawk/up.py'."""
        norm = _normalize_rel_path(rel_path)
        p = Path(norm)
        stem = p.stem
        parts = list(p.with_suffix("").parts)
        if parts and parts[0] in ("src", "lib", "pkg"):
            parts = parts[1:]
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        dotted_cands: list[str] = []
        if parts:
            dotted_cands.append(".".join(parts))
            if len(parts) >= 2:
                dotted_cands.append(".".join(parts[-2:]))
        if stem and stem != "__init__" and stem not in dotted_cands:
            dotted_cands.append(stem)
        return stem, dotted_cands

    def select_tests(
        self,
        changed_files: list[str] | None = None,
        symbols: list[str] | None = None,
        diff_text: str | None = None,
        max_tests: int = 8,
        *,
        _precomputed_impact: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Select and rank the most relevant test files for the given edits and build a pytest command."""
        t0 = time.perf_counter()
        k_cap = max(1, int(max_tests))

        imp = (
            _precomputed_impact
            if _precomputed_impact is not None
            else self.impact(symbols=symbols, changed_files=changed_files, diff_text=diff_text)
        )
        eff_files = list(imp["changed_files"])
        eff_symbols = list(imp["symbols"])
        affected_set = set(imp["affected_files"])
        caller_files = {c["file"] for c in imp["direct_callers"]}
        changed_set = set(eff_files)

        all_test_files = self._discover_test_files()
        disk_cache: dict[str, list[str] | None] = {}

        # Precompile module import regexes and basename token regexes
        mod_specs: list[tuple[str, str, re.Pattern[str], re.Pattern[str]]] = []
        for cf in eff_files:
            stem, dotted_list = self._module_tokens_from_file(cf)
            if not stem or stem == "__init__":
                continue
            # Match `from kvhawk.images import ...`, `import kvhawk.images`, `from kvhawk import images`, `import images`
            import_alts: list[str] = []
            for d in dotted_list:
                esc = re.escape(d)
                import_alts.append(rf"\bfrom\s+{esc}\b")
                import_alts.append(rf"\bimport\s+[^\n#]*\b{esc}\b")
                if "." in d:
                    pkg, mod = d.rsplit(".", 1)
                    import_alts.append(rf"\bfrom\s+{re.escape(pkg)}\s+import\s+[^\n#]*\b{re.escape(mod)}\b")
                    import_alts.append(rf"\b{esc}\.")
            import_re = re.compile("|".join(import_alts))
            # Delimited basename token match (avoids e.g. 'up' matching 'cpu' or 'setup')
            stem_tok_re = re.compile(rf"(?:^|[_/\-.]){re.escape(stem.lower())}(?:[_/\-.]|$)")
            mod_specs.append((cf, stem, import_re, stem_tok_re))

        # Precompile symbol mention regexes (ignore ultra-short or dunder names)
        sym_specs: list[tuple[str, re.Pattern[str]]] = []
        for s in eff_symbols[:24]:
            if len(s) >= 3 and not (s.startswith("__") and s.endswith("__")):
                sym_specs.append((s, re.compile(rf"\b{re.escape(s)}\b")))

        scored: list[tuple[float, str, list[str]]] = []
        for tf in all_test_files:
            score = 0.0
            reasons: list[str] = []

            if tf in changed_set:
                score += 100.0
                reasons.append("modified_test_file")
            if tf in affected_set or tf in caller_files:
                score += 25.0
                reasons.append("graph_caller_impact")

            # Read test file content (disk preferred, fallback to workspace read_file_span)
            lines = self._read_disk_lines(tf, disk_cache)
            if lines is not None:
                content = "\n".join(lines)
            elif hasattr(self.workspace, "read_file_span"):
                try:
                    content = str(self.workspace.read_file_span(tf, line_start=1, line_end=400).get("text") or "")
                except Exception:
                    content = ""
            else:
                content = ""

            tf_low = tf.lower()
            for cf, stem, import_re, stem_tok_re in mod_specs:
                if content and import_re.search(content):
                    score += 30.0
                    reasons.append(f"imports:{stem}")
                if stem_tok_re.search(tf_low):
                    score += 15.0
                    reasons.append(f"filename_match:{stem}")

            if content and sym_specs:
                matched_syms: list[str] = []
                for sym, s_re in sym_specs:
                    if s_re.search(content):
                        matched_syms.append(sym)
                if matched_syms:
                    score += min(32.0, 8.0 * len(matched_syms))
                    reasons.append(f"symbols:{','.join(matched_syms[:4])}")

            if score > 0.0:
                scored.append((score, tf, reasons))

        scored.sort(key=lambda item: (-item[0], item[1]))
        selected = [
            {"test_file": tf, "score": round(sc, 2), "reasons": reasons}
            for sc, tf, reasons in scored[:k_cap]
        ]
        pytest_cmd = (
            "pytest -q " + " ".join(item["test_file"] for item in selected)
            if selected
            else "pytest -q"
        )

        return {
            "ok": True,
            "changed_files": eff_files,
            "symbols": eff_symbols,
            "selected_tests": selected,
            "pytest_command": pytest_cmd,
            "total_test_files_scanned": len(all_test_files),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # ------------------------------------------------------------------
    # 4. preflight(): One-call compound impact + select_tests + secret scan
    # ------------------------------------------------------------------

    def _read_git_diff_head(self) -> str:
        """Read combined staged+unstaged `git diff HEAD` from `repo_root` (fallback to `git diff`)."""
        if self.repo_root is None or not self.repo_root.is_dir():
            return ""
        try:
            proc = subprocess.run(
                ["git", "-C", str(self.repo_root), "diff", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout or ""
            # Fallback for repos with no HEAD commit yet
            chunks: list[str] = []
            for extra_args in (["diff", "--cached"], ["diff"]):
                p2 = subprocess.run(
                    ["git", "-C", str(self.repo_root), *extra_args],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                if p2.returncode == 0 and p2.stdout:
                    chunks.append(p2.stdout)
            return "\n".join(chunks)
        except (OSError, subprocess.SubprocessError):
            return ""

    @staticmethod
    def _scan_diff_added_secrets(diff_text: str) -> tuple[list[str], int]:
        """Scan added `+` lines in a unified diff with `redact_secrets`, never echoing raw values."""
        findings: list[str] = []
        total_secrets = 0
        cur_file = "<diff>"
        for raw_line in (diff_text or "").splitlines():
            if raw_line.startswith("+++ "):
                path_part = raw_line[4:].split("\t", 1)[0].strip()
                if path_part != "/dev/null":
                    cur_file = _normalize_rel_path(path_part) or "<diff>"
                continue
            if raw_line.startswith("diff --git "):
                parts = raw_line.split()
                if len(parts) >= 4:
                    cur_file = _normalize_rel_path(parts[3]) or "<diff>"
                continue
            if raw_line.startswith("+") and not raw_line.startswith("+++"):
                added_code = raw_line[1:]
                _redacted, n_found = redact_secrets(added_code)
                if n_found > 0:
                    total_secrets += n_found
                    findings.append(f"{cur_file}: {n_found} secret pattern(s) in added line")
        return findings, total_secrets

    def preflight(
        self,
        diff_text: str | None = None,
        changed_files: list[str] | None = None,
        max_tests: int = 6,
    ) -> dict[str, Any]:
        """One-call compound preflight: git diff HEAD (if omitted) + impact + select_tests + secret scan."""
        t0 = time.perf_counter()
        k_cap = max(1, int(max_tests))

        eff_diff = str(diff_text) if diff_text else ""
        eff_changed = list(changed_files) if changed_files else []
        if eff_diff:
            diff_source = "explicit"
        elif eff_changed:
            diff_source = "changed_files"
        else:
            eff_diff = self._read_git_diff_head()
            diff_source = "git_diff_head" if eff_diff.strip() else "empty"

        if diff_source == "empty" and not eff_changed and not eff_diff.strip():
            return {
                "ok": False,
                "verdict": "incomplete",
                "risk_level": "unknown",
                "reason": "could not read git diff; pass diff_text or changed_files",
                "changed_files": [],
                "breaking_warnings": [],
                "selected_tests": [],
                "pytest_command": "",
                "secrets_found": [],
                "n_secrets_found": 0,
                "diff_source": diff_source,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        secrets_found, n_secrets = self._scan_diff_added_secrets(eff_diff) if eff_diff else ([], 0)

        imp = self.impact(
            changed_files=eff_changed or None,
            diff_text=eff_diff or None,
        )
        sel = self.select_tests(
            changed_files=imp["changed_files"] or eff_changed or None,
            symbols=imp["symbols"] or None,
            diff_text=eff_diff or None,
            max_tests=k_cap,
            _precomputed_impact=imp,
        )

        breaking = list(imp.get("breaking_warnings") or [])[:6]
        risk_level = str(imp.get("risk_level") or "low")
        if n_secrets > 0:
            verdict = "block_secret"
        elif breaking or risk_level in ("high", "medium"):
            verdict = "warn"
        else:
            verdict = "ok"

        return {
            "ok": True,
            "verdict": verdict,
            "risk_level": risk_level,
            "changed_files": list(imp.get("changed_files") or [])[:12],
            "breaking_warnings": breaking,
            "selected_tests": [t["test_file"] for t in (sel.get("selected_tests") or [])[:k_cap]],
            "pytest_command": str(sel.get("pytest_command") or "pytest -q"),
            "secrets_found": secrets_found[:6],
            "n_secrets_found": int(n_secrets),
            "diff_source": diff_source,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
