"""Local dogfood logger, simulated savings ledger, and live repo calibration.

Pure stdlib + lazy Zero-PyTorch workspace helpers. Never logs raw file contents or secrets.
"""
from __future__ import annotations

import ast
import json
import math
import os
import platform
import re
import tempfile
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

DEFAULT_CALIBRATION_FACTOR = 0.48  # Conservative empirical agent factor (~-47.5% A/B)
MAX_LOG_BYTES = 20 * 1024 * 1024  # 20 MB rotation threshold

MODEL_INPUT_RATES_USD_PER_1M: dict[str, float] = {
    "claude_sonnet_3usd_per_1m": 3.0,
    "claude_opus_15usd_per_1m": 15.0,
    "gemini_pro_2.5usd_per_1m": 2.5,
    "gpt5_codex_2.5usd_per_1m": 2.5,
}

_CODE_EXTS = frozenset({
    ".py", ".pyi", ".c", ".cc", ".cpp", ".cxx", ".cu", ".h", ".hpp", ".hh", ".hxx",
    ".go", ".rs", ".ts", ".tsx", ".js", ".jsx", ".java", ".rb", ".php", ".cs",
    ".swift", ".kt", ".kts", ".scala", ".sh", ".bash", ".zsh", ".lua", ".pl",
    ".r", ".m", ".mm", ".zig", ".nim", ".ex", ".exs", ".erl", ".clj", ".hs",
    ".ml", ".sql", ".vue", ".svelte", ".lean",
})

_FALLBACK_SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", "node_modules", ".venv", "venv", "dist", "build", ".kvhawk",
})

_DEF_IDENT_RE = re.compile(
    r"\b(?:def|async\s+def|class|struct|interface|enum|func|fn|function|type)\s+([A-Za-z_][A-Za-z0-9_]{3,})"
)
_GENERIC_SYMBOLS = frozenset({
    "main", "init", "setup", "teardown", "test", "helper", "utils", "config",
    "run", "start", "stop", "close", "open", "read", "write", "load", "save",
})
_SECRET_SNIP_RE = re.compile(r"(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{8,}|AIza[A-Za-z0-9_-]{8,}|Bearer\s+\S+)")

_ADVICE_NO_GO = "Repo is small enough for direct agent reads - skip KVHawk brief here, or use only remember/handoff."
_ADVICE_CONDITIONAL = "Useful for multi-file brief, /compact remember, and cross-agent handoff; plain grep is fine for 1-file exact lookups."
_ADVICE_GO = "Strong fit - KVHawk materially cuts context burn on this codebase."


def _kvhawk_home_dir() -> Path:
    env_home = os.environ.get("KVHAWK_HOME")
    if env_home:
        return Path(env_home).expanduser()
    try:
        return Path.home() / ".kvhawk"
    except RuntimeError:
        return Path(tempfile.gettempdir()) / ".kvhawk"


def _dogfood_log_path() -> Path:
    return _kvhawk_home_dir() / "dogfood.jsonl"


def _config_path() -> Path:
    return _kvhawk_home_dir() / "config.json"


def _logging_disabled() -> bool:
    if os.environ.get("KVHAWK_NO_LOG", "").strip().lower() in ("1", "true", "yes"):
        return True
    if os.environ.get("KVHAWK_NO_DOGFOOD_LOG", "").strip().lower() in ("1", "true", "yes"):
        return True
    if os.environ.get("PYTEST_CURRENT_TEST") and not os.environ.get("KVHAWK_HOME"):
        return True
    return False


def _canon_repo(repo: str | Path | None) -> str:
    if repo is None:
        return ""
    raw = str(repo).strip()
    if not raw:
        return ""
    try:
        return str(Path(raw).expanduser().resolve())
    except OSError:
        return raw


_PROJECT_MARKERS: frozenset[str] = frozenset({
    "pyproject.toml", "setup.py", "setup.cfg", "package.json", "Cargo.toml",
    "go.mod", "Makefile", "CMakeLists.txt", "pom.xml", "build.gradle",
    "Gemfile", "composer.json", "flake.nix", "BUILD", "WORKSPACE",
})


def is_indexable_repo_dir(path: str | Path, *, explicit: bool = False) -> bool:
    """Return True iff `path` is a safe repository/project directory to open & index.

    Hard-excludes `$HOME`, `KVHAWK_HOME` (`~/.kvhawk`), `/tmp`, and filesystem roots so
    running `kvhawk stats --savings` outside a repo never crawls `$HOME` or collides
    with `~/.kvhawk/dogfood.jsonl`.
    """
    try:
        p = Path(path).expanduser().resolve()
    except (OSError, RuntimeError):
        return False
    if not p.exists():
        return False
    if p.is_file():
        return p.name == "image_manifest.json" or p.suffix.lower() == ".kvimage"
    if not p.is_dir():
        return False

    blocked: set[Path] = {Path(p.anchor)}
    for fn in (Path.home, _kvhawk_home_dir, lambda: Path(tempfile.gettempdir())):
        try:
            blocked.add(fn().expanduser().resolve())
        except (OSError, RuntimeError):
            pass

    if p in blocked:
        return (p / "image_manifest.json").is_file()

    if (
        (p / "image_manifest.json").is_file()
        or (p / ".kvhawk" / "manifest.json").is_file()
        or (p / ".kvhawk" / "cache_manifest.json").is_file()
    ):
        return True

    # Walk parents for VCS markers, stopping strictly before $HOME / /tmp / root.
    for cur in (p, *p.parents):
        if cur in blocked:
            break
        if (cur / ".git").exists() or (cur / ".hg").is_dir() or (cur / ".svn").is_dir():
            return True

    for marker in _PROJECT_MARKERS:
        if (p / marker).exists():
            return True

    if explicit:
        # Bounded shallow scan for synthetic/non-git directories passed explicitly.
        try:
            checked = 0
            for entry in os.scandir(p):
                checked += 1
                if checked > 64:
                    break
                if entry.name.startswith("."):
                    continue
                if entry.is_file() and Path(entry.name).suffix.lower() in _CODE_EXTS:
                    return True
                if entry.is_dir():
                    sub_checked = 0
                    try:
                        for sub in os.scandir(entry.path):
                            sub_checked += 1
                            if sub_checked > 32:
                                break
                            if sub.is_file() and Path(sub.name).suffix.lower() in _CODE_EXTS:
                                return True
                    except OSError:
                        pass
        except OSError:
            return False

    return False


def _sanitize_exts(exts: Iterable[str] | None) -> list[str]:
    out: set[str] = set()
    for ext in exts or ():
        s = str(ext).strip().lower()
        if not s:
            continue
        if not s.startswith("."):
            s = f".{s}"
        if len(s) <= 16:
            out.add(s)
    return sorted(out)


def _sanitize_err(err: Any) -> str | None:
    if err is None:
        return None
    if isinstance(err, BaseException):
        msg = f"{type(err).__name__}: {err}"
    else:
        msg = str(err)
    msg = _SECRET_SNIP_RE.sub("[REDACTED]", msg).replace("\n", " ").strip()
    return msg[:160] if msg else None


def load_kvhawk_config() -> dict[str, Any]:
    p = _config_path()
    try:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save_repo_calibration(repo_key: str, record: dict[str, Any]) -> Path:
    p = _config_path()
    cur = load_kvhawk_config()
    calibrations = cur.get("calibrations")
    if not isinstance(calibrations, dict):
        calibrations = {}
    else:
        calibrations = dict(calibrations)
    calibrations[repo_key] = dict(record)
    cur["calibrations"] = calibrations
    _atomic_write_json(p, cur)
    return p


def get_repo_calibration(path: str | Path) -> dict[str, Any] | None:
    cfg = load_kvhawk_config()
    cals = cfg.get("calibrations")
    if not isinstance(cals, dict):
        return None
    key = _canon_repo(path)
    rec = cals.get(key)
    if isinstance(rec, dict):
        return rec
    raw = str(path).strip()
    rec = cals.get(raw)
    return rec if isinstance(rec, dict) else None


def log_dogfood_event(
    cmd: str,
    repo: str | Path,
    mode: str,
    elapsed_ms: float,
    brief_toks: int = 0,
    full_toks: int = 0,
    hits: int = 0,
    exts: Iterable[str] = (),
    err: Any = None,
    *,
    source: str | None = None,
    backend: str | None = None,
    session_id: str | None = None,
    top_score: float | None = None,
    n_files: int | None = None,
    reranker_active: bool | None = None,
    cache_hit: bool | None = None,
) -> None:
    """Append a single compact JSON event to KVHAWK_HOME/dogfood.jsonl. Never raises."""
    if _logging_disabled():
        return
    try:
        log_path = _dogfood_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)

        entry: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "cmd": str(cmd),
            "repo": _canon_repo(repo),
            "mode": str(mode),
            "elapsed_ms": round(max(0.0, float(elapsed_ms)), 3),
            "brief_toks": max(0, int(brief_toks or 0)),
            "full_toks": max(0, int(full_toks or 0)),
            "hits": max(0, int(hits or 0)),
            "exts": _sanitize_exts(exts),
        }
        if source:
            entry["source"] = re.sub(r"[^A-Za-z0-9_.-]", "", str(source))[:32]
        if backend:
            entry["backend"] = re.sub(r"[^A-Za-z0-9_.-]", "", str(backend))[:32]
        if session_id:
            sid = re.sub(r"[^A-Za-z0-9_.-]", "", str(session_id))[:32]
            if sid:
                entry["session_id"] = sid
        if top_score is not None:
            entry["top_score"] = round(float(top_score), 4)
        if n_files is not None:
            entry["n_files"] = max(0, int(n_files))
        if reranker_active is not None:
            entry["reranker_active"] = bool(reranker_active)
        if cache_hit is not None:
            entry["cache_hit"] = bool(cache_hit)
        err_s = _sanitize_err(err)
        if err_s is not None:
            entry["err"] = err_s
        line = json.dumps(entry, separators=(",", ":"), default=str) + "\n"

        lock_fh = None
        try:
            if fcntl is not None:
                try:
                    lock_fh = open(log_path.with_name(".dogfood.lock"), "a", encoding="utf-8")
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                except OSError:
                    lock_fh = None
            try:
                if log_path.is_file() and log_path.stat().st_size > MAX_LOG_BYTES:
                    backup = log_path.with_name(f"{log_path.name}.1")
                    os.replace(log_path, backup)
            except OSError:
                pass
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(line)
        finally:
            if lock_fh is not None:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)  # type: ignore[union-attr]
                except OSError:
                    pass
                lock_fh.close()
    except Exception:
        pass


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo))


def summarize_dogfood(
    repo_filter: str | Path | None = None,
    calibration_factor: float | None = None,
) -> dict[str, Any]:
    """Read KVHAWK_HOME/dogfood.jsonl and compute cumulative savings + simulated USD saved."""
    log_path = _dogfood_log_path()
    canon_filter = _canon_repo(repo_filter) if repo_filter is not None else None
    raw_filter = str(repo_filter).strip() if repo_filter is not None else None

    if calibration_factor is not None:
        factor = max(0.0, float(calibration_factor))
    elif repo_filter is not None:
        cal = get_repo_calibration(repo_filter)
        if isinstance(cal, dict) and cal.get("calibration_factor") is not None:
            factor = max(0.0, float(cal["calibration_factor"]))
        else:
            factor = DEFAULT_CALIBRATION_FACTOR
    else:
        factor = DEFAULT_CALIBRATION_FACTOR

    events: list[dict[str, Any]] = []
    if log_path.is_file():
        try:
            with open(log_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    if canon_filter is not None:
                        ev_repo = str(obj.get("repo") or "")
                        if ev_repo != canon_filter and ev_repo != raw_filter:
                            continue
                    events.append(obj)
        except OSError:
            pass

    by_cmd: dict[str, int] = {}
    by_ext: dict[str, int] = {}
    by_source: dict[str, int] = {}
    by_backend: dict[str, int] = {}
    total_brief_toks = 0
    total_full_toks = 0
    zero_hit_calls = 0
    latencies: list[float] = []

    for ev in events:
        cmd = str(ev.get("cmd") or "unknown")
        by_cmd[cmd] = by_cmd.get(cmd, 0) + 1
        if ev.get("source"):
            k = str(ev["source"])
            by_source[k] = by_source.get(k, 0) + 1
        if ev.get("backend"):
            k = str(ev["backend"])
            by_backend[k] = by_backend.get(k, 0) + 1
        total_brief_toks += max(0, int(ev.get("brief_toks") or 0))
        total_full_toks += max(0, int(ev.get("full_toks") or 0))
        if int(ev.get("hits") or 0) == 0:
            zero_hit_calls += 1
        if ev.get("elapsed_ms") is not None:
            try:
                latencies.append(max(0.0, float(ev["elapsed_ms"])))
            except (TypeError, ValueError):
                pass
        for ext in ev.get("exts") or ():
            es = str(ext).strip().lower()
            if es:
                by_ext[es] = by_ext.get(es, 0) + 1

    latencies.sort()
    raw_tokens_saved = max(0, total_full_toks - total_brief_toks)
    calibrated_tokens_saved = int(round(raw_tokens_saved * factor))
    simulated_usd_saved = {
        k: round((calibrated_tokens_saved / 1_000_000.0) * rate, 6)
        for k, rate in MODEL_INPUT_RATES_USD_PER_1M.items()
    }

    return {
        "log_path": str(log_path),
        "total_calls": len(events),
        "by_cmd": by_cmd,
        "total_brief_toks": total_brief_toks,
        "total_full_toks": total_full_toks,
        "raw_tokens_saved": raw_tokens_saved,
        "calibration_factor": round(factor, 4),
        "calibrated_tokens_saved": calibrated_tokens_saved,
        "p50_ms": round(_percentile(latencies, 50.0), 2),
        "p95_ms": round(_percentile(latencies, 95.0), 2),
        "zero_hit_calls": zero_hit_calls,
        "by_ext": by_ext,
        "by_source": by_source,
        "by_backend": by_backend,
        "simulated_usd_saved": simulated_usd_saved,
    }


def _scan_repo_code_stats(root: Path) -> tuple[list[tuple[Path, str, int]], int, int]:
    """Return (code_file_entries[(abs_path, rel_path, size_bytes)], total_files, total_bytes)."""
    try:
        from .workspace import IgnoreFirewall, _iter_repo_stats

        fw = IgnoreFirewall(root if root.is_dir() else root.parent, block_secrets=True)
        stats_map, _ = _iter_repo_stats(root, firewall=fw)
        code_entries: list[tuple[Path, str, int]] = []
        total_bytes = 0
        for rel in sorted(stats_map.keys()):
            fpath, sz, _ = stats_map[rel]
            total_bytes += sz
            if Path(rel).suffix.lower() in _CODE_EXTS:
                code_entries.append((Path(fpath), rel, sz))
        return code_entries, len(stats_map), total_bytes
    except Exception:
        code_entries = []
        total_files = 0
        total_bytes = 0
        for dirpath, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in _FALLBACK_SKIP_DIRS)
            for fn in sorted(files):
                fp = Path(dirpath) / fn
                try:
                    sz = fp.stat().st_size
                except OSError:
                    continue
                if sz <= 0:
                    continue
                rel = str(fp.relative_to(root)).replace("\\", "/")
                total_files += 1
                total_bytes += sz
                if fp.suffix.lower() in _CODE_EXTS:
                    code_entries.append((fp, rel, sz))
        return code_entries, total_files, total_bytes


def _extract_symbols_from_file(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")[:65536]
    except OSError:
        return []
    found: list[str] = []
    if path.suffix.lower() == ".py":
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    name = node.name
                    if len(name) >= 4 and not name.startswith("__") and name.lower() not in _GENERIC_SYMBOLS:
                        found.append(name)
        except SyntaxError:
            pass
    if not found:
        for m in _DEF_IDENT_RE.finditer(text):
            name = m.group(1)
            if len(name) >= 4 and not name.startswith("__") and name.lower() not in _GENERIC_SYMBOLS:
                found.append(name)
    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for name in found:
        if name not in seen:
            seen.add(name)
            uniq.append(name)
    return uniq


def _sample_repo_queries(code_entries: list[tuple[Path, str, int]], max_queries: int) -> list[str]:
    if max_queries <= 0 or not code_entries:
        return []
    impl_entries = [
        e for e in code_entries
        if not Path(e[1]).name.startswith("test_") and "/tests/" not in f"/{e[1]}"
    ]
    pool = impl_entries or code_entries
    n_inspect = min(len(pool), max(12, max_queries * 5))
    if len(pool) <= n_inspect:
        picked = pool
    else:
        step = len(pool) / n_inspect
        picked = [pool[int(i * step)] for i in range(n_inspect)]

    queries: list[str] = []
    seen: set[str] = set()
    for fpath, _, _ in picked:
        syms = _extract_symbols_from_file(fpath)
        for s in syms:
            if s not in seen:
                seen.add(s)
                queries.append(s)
                break
        if len(queries) >= max_queries:
            return queries

    # Second pass: take additional symbols from the same picked files if still short
    for fpath, _, _ in picked:
        for s in _extract_symbols_from_file(fpath):
            if s not in seen:
                seen.add(s)
                queries.append(s)
                if len(queries) >= max_queries:
                    return queries

    # Final fallback: file stems
    for _, rel, _ in picked:
        stem = Path(rel).stem
        if stem and stem not in seen and stem.lower() not in _GENERIC_SYMBOLS:
            seen.add(stem)
            queries.append(stem)
            if len(queries) >= max_queries:
                return queries

    return queries or ["project overview main"]


def _naive_grep_baseline_tokens(query: str, code_entries: list[tuple[Path, str, int]], max_match_files: int = 25) -> int:
    """Estimate tokens if an agent grepped for `query` and read matching code files whole."""
    if not query or not code_entries:
        return 0
    matched_toks = 0
    matched_count = 0
    for fpath, _, sz in code_entries[:500]:
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if query in text:
            matched_toks += (sz + 3) // 4
            matched_count += 1
            if matched_count >= max_match_files:
                break
    return matched_toks


def _compute_verdict(code_files: int, repo_est_tokens: int, measured_pct_saved: float) -> tuple[str, str]:
    if code_files < 25 or repo_est_tokens < 50_000 or measured_pct_saved < 20.0:
        return "NO-GO", _ADVICE_NO_GO
    if code_files < 100 or measured_pct_saved < 50.0:
        return "CONDITIONAL", _ADVICE_CONDITIONAL
    return "GO", _ADVICE_GO


def calibrate_repo(
    path: str | Path = ".",
    mode: str = "lexical",
    max_queries: int = 3,
) -> dict[str, Any]:
    """Scan a repository, benchmark real symbol briefs vs full-file baseline, and persist GO/CONDITIONAL/NO-GO."""
    from .facade import DailyWorkspace

    root = Path(path).expanduser().resolve()
    repo_key = str(root)
    code_entries, total_files, total_bytes = _scan_repo_code_stats(root)
    code_files = len(code_entries)
    code_bytes = sum(sz for _, _, sz in code_entries)
    repo_est_tokens = ((code_bytes if code_files > 0 else total_bytes) + 3) // 4

    queries = _sample_repo_queries(code_entries, max(1, int(max_queries)))
    samples: list[dict[str, Any]] = []
    total_brief_toks = 0
    total_full_toks = 0
    latencies: list[float] = []

    with DailyWorkspace(root, mode=mode, profile="daily", log_dogfood=False) as ws:
        for q in queries:
            t0 = time.perf_counter()
            res = ws.brief(q, max_tokens=400)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            latencies.append(elapsed_ms)

            brief_toks = int(res.get("tokens_brief") or 0)
            if brief_toks <= 0:
                pkt = str(res.get("context_packet") or res.get("summary") or "")
                brief_toks = (len(pkt) + 3) // 4
            brief_full = int(res.get("tokens_full_files") or 0)
            grep_full = _naive_grep_baseline_tokens(q, code_entries)
            full_toks = max(brief_full, grep_full)

            pct_saved = round(max(0.0, (1.0 - (brief_toks / full_toks)) * 100.0), 2) if full_toks > 0 else 0.0
            hits = len(res.get("citations") or [])
            total_brief_toks += brief_toks
            total_full_toks += full_toks
            samples.append({
                "query": q,
                "elapsed_ms": elapsed_ms,
                "brief_toks": brief_toks,
                "full_toks": full_toks,
                "pct_saved": pct_saved,
                "hits": hits,
            })

    measured_pct_saved = (
        round(max(0.0, (1.0 - (total_brief_toks / total_full_toks)) * 100.0), 2)
        if total_full_toks > 0
        else 0.0
    )
    verdict, advice = _compute_verdict(code_files, repo_est_tokens, measured_pct_saved)
    calibration_factor = (
        round(min(0.65, max(0.0, DEFAULT_CALIBRATION_FACTOR * (measured_pct_saved / 95.0))), 4)
        if measured_pct_saved > 0.0
        else 0.0
    )
    ts = datetime.now(timezone.utc).isoformat()

    record = {
        "verdict": verdict,
        "advice": advice,
        "calibration_factor": calibration_factor,
        "measured_pct_saved": measured_pct_saved,
        "code_files": code_files,
        "repo_est_tokens": repo_est_tokens,
        "mode": mode,
        "timestamp": ts,
    }
    cfg_path = save_repo_calibration(repo_key, record)

    lat_sorted = sorted(latencies)
    avg_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    return {
        "ok": True,
        "repo_path": repo_key,
        "mode": mode,
        "code_files": code_files,
        "total_files": total_files,
        "repo_est_tokens": repo_est_tokens,
        "queries_run": len(samples),
        "samples": samples,
        "avg_elapsed_ms": avg_ms,
        "p50_ms": round(_percentile(lat_sorted, 50.0), 2),
        "total_brief_toks": total_brief_toks,
        "total_full_toks": total_full_toks,
        "measured_pct_saved": measured_pct_saved,
        "calibration_factor": calibration_factor,
        "verdict": verdict,
        "advice": advice,
        "timestamp": ts,
        "config_path": str(cfg_path),
    }


def _fmt_tok_compact(n: int) -> str:
    if n >= 1000:
        return f"{n / 1000.0:.1f}K"
    return str(n)


def format_dogfood_line(ev: dict[str, Any]) -> str:
    """Format one dogfood event into a compact 1-line debug entry."""
    ts_raw = str(ev.get("ts") or "")
    hhmmss = "--:--:--"
    if ts_raw:
        try:
            dt = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
            hhmmss = dt.strftime("%H:%M:%S")
        except ValueError:
            if len(ts_raw) >= 19 and ts_raw[10] in ("T", " "):
                hhmmss = ts_raw[11:19]

    cmd = str(ev.get("cmd") or "?")
    try:
        ms = max(0.0, float(ev.get("elapsed_ms") or 0.0))
    except (TypeError, ValueError):
        ms = 0.0
    ms_str = f"{int(round(ms))}ms" if ms >= 10.0 or ms == 0.0 else f"{ms:.1f}ms"

    brief_toks = max(0, int(ev.get("brief_toks") or 0))
    full_toks = max(0, int(ev.get("full_toks") or 0))
    if full_toks > 0:
        pct = max(0.0, (1.0 - (brief_toks / full_toks)) * 100.0)
        tok_part = f"{_fmt_tok_compact(brief_toks)} vs {_fmt_tok_compact(full_toks)} tok ({pct:.1f}%)"
    elif brief_toks > 0:
        tok_part = f"{_fmt_tok_compact(brief_toks)} tok"
    else:
        tok_part = "0 tok"

    hits = max(0, int(ev.get("hits") or 0))
    exts = [str(e).lstrip(".").lower() for e in (ev.get("exts") or ()) if str(e).strip()]
    ext_part = f" [{','.join(exts)}]" if exts else ""

    flags: list[str] = []
    if ms > 500.0:
        flags.append("[SLOW >500ms]")
    if hits == 0:
        flags.append("[ZERO-HIT]")
    if ev.get("err"):
        flags.append(f"[ERR: {ev['err']}]")
    flag_part = (" " + " ".join(flags)) if flags else ""

    pfx = ""
    if ev.get("backend") == "uds":
        pfx = "[uds] "
    elif ev.get("source"):
        pfx = "[" + re.sub(r"[^A-Za-z0-9_.-]", "?", str(ev["source"])) + "] "
    return f"{pfx}[{hhmmss}] {cmd} | {ms_str} | {tok_part} | {hits} hits{ext_part}{flag_part}"


def read_recent_dogfood_events(limit: int = 20) -> list[dict[str, Any]]:
    log_path = _dogfood_log_path()
    if not log_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        with open(log_path, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        out.append(obj)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    if limit > 0:
        return out[-limit:]
    return out


def watch_dogfood_log(*, silent: bool = False, once: bool = False, limit: int = 20, interval: float = 0.5) -> int:
    """Tail KVHAWK_HOME/dogfood.jsonl cleanly for live tab debugging."""
    log_path = _dogfood_log_path()
    if once:
        if not silent:
            events = read_recent_dogfood_events(limit=limit)
            if not events:
                print("(no dogfood events yet)")
            else:
                for ev in events:
                    print(format_dogfood_line(ev))
        return 0

    pos = 0
    if log_path.is_file():
        recent = read_recent_dogfood_events(limit=limit)
        if not silent:
            for ev in recent:
                print(format_dogfood_line(ev), flush=True)
        try:
            pos = log_path.stat().st_size
        except OSError:
            pos = 0

    try:
        while True:
            time.sleep(max(0.05, float(interval)))
            if not log_path.is_file():
                pos = 0
                continue
            try:
                sz = log_path.stat().st_size
                if sz < pos:
                    pos = 0
                if sz > pos:
                    with open(log_path, "r", encoding="utf-8") as fh:
                        fh.seek(pos)
                        chunk = fh.read()
                        pos = fh.tell()
                    if not silent and chunk:
                        for line in chunk.splitlines():
                            s = line.strip()
                            if not s:
                                continue
                            try:
                                obj = json.loads(s)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(obj, dict):
                                print(format_dogfood_line(obj), flush=True)
            except OSError:
                continue
    except KeyboardInterrupt:
        return 0


def maybe_star_prompt(calibrated_tokens_saved: int) -> str | None:
    """Show a 1-time gentle star prompt once >= 100k calibrated tokens are saved."""
    if int(calibrated_tokens_saved or 0) < 100_000:
        return None
    cfg = load_kvhawk_config()
    if cfg.get("star_prompted") is True:
        return None
    try:
        cfg["star_prompted"] = True
        _atomic_write_json(_config_path(), cfg)
    except Exception:
        pass
    return (
        f"KVHawk has saved ~{int(calibrated_tokens_saved):,} calibrated tokens here! "
        "If it's helping, a GitHub star helps others find it: https://github.com/barrhawk/kvhawk"
    )


_UNIX_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._-]+){2,}")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s]+")


def _scrub_paths_and_secrets(text: str) -> str:
    s = _SECRET_SNIP_RE.sub("[REDACTED]", str(text or ""))
    s = _UNIX_PATH_RE.sub("[PATH]", s)
    s = _WIN_PATH_RE.sub("[PATH]", s)
    return s.strip()


def build_sanitized_feedback_report(
    message: str = "",
    *,
    is_bug: bool = False,
    repo_path: str | Path = ".",
) -> dict[str, Any]:
    """Build strictly sanitized telemetry + pre-filled GitHub issue URL (zero paths, code, or secrets)."""
    from . import __version__

    ledger = summarize_dogfood()
    cal = get_repo_calibration(repo_path)
    verdict = str(cal.get("verdict")) if isinstance(cal, dict) and cal.get("verdict") else "uncalibrated"

    recent_raw = read_recent_dogfood_events(limit=5)
    recent_anon: list[dict[str, Any]] = []
    for ev in recent_raw:
        recent_anon.append({
            "cmd": str(ev.get("cmd") or "?"),
            "mode": str(ev.get("mode") or "?"),
            "elapsed_ms": round(max(0.0, float(ev.get("elapsed_ms") or 0.0)), 2),
            "brief_toks": max(0, int(ev.get("brief_toks") or 0)),
            "full_toks": max(0, int(ev.get("full_toks") or 0)),
            "hits": max(0, int(ev.get("hits") or 0)),
            "exts": _sanitize_exts(ev.get("exts") or ()),
            "has_err": bool(ev.get("err")),
        })

    clean_msg = _scrub_paths_and_secrets(message)
    payload: dict[str, Any] = {
        "kind": "bug" if is_bug else "feedback",
        "version": __version__,
        "os": f"{platform.system()} {platform.release()}".strip(),
        "python": platform.python_version(),
        "verdict": verdict,
        "p50_ms": ledger["p50_ms"],
        "total_calls": ledger["total_calls"],
        "exts": sorted(ledger["by_ext"].keys()),
        "recent_events": recent_anon,
    }
    if clean_msg:
        payload["message"] = clean_msg

    kind_label = "Bug" if is_bug else "Feedback"
    title_tail = clean_msg[:60] if clean_msg else f"v{__version__} ({verdict}, p50={ledger['p50_ms']}ms)"
    title = f"[{kind_label}] {title_tail}"
    body_lines = [
        f"## Summary\n{clean_msg or '(add details here)'}",
        "## Sanitized Telemetry",
        "```json",
        json.dumps(payload, indent=2),
        "```",
    ]
    body = "\n\n".join(body_lines)
    params = urllib.parse.urlencode({
        "title": title,
        "labels": "bug" if is_bug else "enhancement",
        "body": body,
    })
    issue_url = f"https://github.com/barrhawk/kvhawk/issues/new?{params}"
    discussions_url = "https://github.com/barrhawk/kvhawk/discussions"

    return {
        "ok": True,
        "payload": payload,
        "issue_url": issue_url,
        "discussions_url": discussions_url,
    }


def _parse_since_timedelta(since: str | None) -> timedelta | None:
    raw = str(since or "24h").strip().lower()
    if raw in ("all", "ever", ""):
        return None
    if raw.endswith("h") and raw[:-1].isdigit():
        return timedelta(hours=max(1, int(raw[:-1])))
    if raw.endswith("d") and raw[:-1].isdigit():
        return timedelta(days=max(1, int(raw[:-1])))
    if raw.endswith("w") and raw[:-1].isdigit():
        return timedelta(weeks=max(1, int(raw[:-1])))
    if raw.endswith("m") and raw[:-1].isdigit():
        return timedelta(minutes=max(1, int(raw[:-1])))
    if raw.isdigit():
        return timedelta(hours=max(1, int(raw)))
    return timedelta(hours=24)


def _compact_tokens_ascii(tokens: int) -> str:
    val = max(0, int(tokens))
    if val >= 1_000_000:
        s = f"{val / 1_000_000:.1f}"
        return f"{s[:-2] if s.endswith('.0') else s}M"
    if val >= 10_000:
        return f"{round(val / 1000.0)}K"
    if val >= 1_000:
        s = f"{val / 1000.0:.1f}"
        return f"{s[:-2] if s.endswith('.0') else s}K"
    return str(val)


def summarize_statusline(
    *,
    since: str = "24h",
    log_path: str | Path | None = None,
    now: datetime | None = None,
    calibration_factor: float | None = None,
) -> dict[str, Any]:
    """Compute compact live token-receipt stats from dogfood.jsonl for statusline widgets."""
    path = Path(log_path).expanduser() if log_path is not None else _dogfood_log_path()
    factor = DEFAULT_CALIBRATION_FACTOR if calibration_factor is None else max(0.0, float(calibration_factor))
    window_td = _parse_since_timedelta(since)
    ref_now = now if now is not None else datetime.now(timezone.utc)
    cutoff = (ref_now - window_td) if window_td is not None else None

    calls = 0
    hits_positive = 0
    raw_saved = 0
    explicit_saved = 0
    latencies: list[float] = []

    if path.is_file():
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        ev = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(ev, dict):
                        continue
                    if cutoff is not None:
                        ts_raw = str(ev.get("ts") or "").strip()
                        if ts_raw:
                            try:
                                dt = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                                if dt.tzinfo is None:
                                    dt = dt.replace(tzinfo=timezone.utc)
                                if dt < cutoff:
                                    continue
                            except ValueError:
                                pass
                    calls += 1
                    if int(ev.get("hits") or 0) > 0:
                        hits_positive += 1
                    bt = max(0, int(ev.get("brief_toks") or 0))
                    ft = max(0, int(ev.get("full_toks") or 0))
                    if ft > bt:
                        raw_saved += ft - bt
                    elif isinstance(ev.get("tokens_saved"), (int, float)):
                        explicit_saved += max(0, int(ev["tokens_saved"]))
                    lat = ev.get("elapsed_ms")
                    if isinstance(lat, (int, float)) and math.isfinite(float(lat)):
                        latencies.append(max(0.0, float(lat)))
        except OSError:
            pass

    cal_saved = int(round(raw_saved * factor)) + explicit_saved
    total_raw = raw_saved + explicit_saved
    usd_saved = round((cal_saved / 1_000_000.0) * 3.0, 2)
    hit_rate_pct = round((100.0 * hits_positive) / calls) if calls > 0 else 0
    latencies.sort()
    p50_ms = round(_percentile(latencies, 50.0)) if latencies else 0

    return {
        "ok": True,
        "since": str(since or "24h"),
        "log_path": str(path),
        "calls": calls,
        "raw_tokens_saved": total_raw,
        "calibrated_tokens_saved": cal_saved,
        "tokens_compact": _compact_tokens_ascii(cal_saved),
        "usd_saved": usd_saved,
        "hit_rate_pct": int(hit_rate_pct),
        "p50_ms": int(p50_ms),
    }


def format_statusline(summary: dict[str, Any], fmt: str = "plain") -> str:
    """Format a compact, ASCII-safe 1-line statusline widget for Claude Code, tmux, or Starship."""
    mode = str(fmt or "plain").strip().lower()
    calls = int(summary.get("calls") or 0)
    tok_s = str(summary.get("tokens_compact") or _compact_tokens_ascii(int(summary.get("calibrated_tokens_saved") or 0)))
    usd = float(summary.get("usd_saved") or 0.0)
    hit_pct = int(summary.get("hit_rate_pct") or 0)
    p50_ms = int(summary.get("p50_ms") or 0)

    if calls <= 0:
        core = "ready | 0 tok saved ($0.00) | 0% hit | 0ms p50"
    else:
        core = f"saved {tok_s} tok (${usd:.2f}) | {hit_pct}% hit | {p50_ms}ms p50"

    if mode == "tmux":
        return f"#[fg=cyan]KVHawk#[default] {core}"
    if mode == "starship":
        return f"[KVHawk {core}]"
    return f"KVHawk {core}"
