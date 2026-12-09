"""Self-update checker, 24h config cache, and inline release-notes fetcher.

Pure stdlib (urllib.request, json, subprocess). Never blocks offline or raises on network failure.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .dogfood import _atomic_write_json, _config_path, load_kvhawk_config

PYPI_URL = "https://pypi.org/pypi/kvhawk/json"
GITHUB_RELEASE_URL = "https://api.github.com/repos/barrhawk/kvhawk/releases/latest"
UPDATE_CACHE_TTL_S = 86400.0
HTTP_TIMEOUT_S = 3.0


def _parse_version_tuple(raw: str | None) -> tuple[int, ...]:
    s = str(raw or "").strip().lstrip("vV")
    nums: list[int] = []
    for part in re.split(r"[.\-+_]", s):
        m = re.match(r"^(\d+)", part)
        if m:
            nums.append(int(m.group(1)))
        elif nums:
            break
    return tuple(nums) if nums else (0,)


def _is_newer_version(latest: str | None, current: str) -> bool:
    if not latest:
        return False
    return _parse_version_tuple(latest) > _parse_version_tuple(current)


def _fetch_json(url: str, timeout_s: float = HTTP_TIMEOUT_S) -> dict[str, Any] | None:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": f"kvhawk/{__version__}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def _extract_bullets(markdown_text: str, limit: int = 8) -> list[str]:
    bullets: list[str] = []
    for line in str(markdown_text or "").splitlines():
        s = line.strip()
        if s.startswith(("- ", "* ")):
            item = s[2:].strip()
            if item:
                bullets.append(item)
                if len(bullets) >= limit:
                    break
    if not bullets:
        for line in str(markdown_text or "").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                bullets.append(s)
                if len(bullets) >= limit:
                    break
    return bullets


def _read_local_changelog_notes(limit: int = 8) -> list[str]:
    candidates = [
        Path(__file__).resolve().parents[2] / "CHANGELOG.md",
        Path.cwd() / "CHANGELOG.md",
    ]
    for p in candidates:
        try:
            if not p.is_file():
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            sections = re.split(r"(?m)^##\s+", text)
            for sec in sections[1:]:
                bullets = _extract_bullets(sec, limit=limit)
                if bullets:
                    return bullets
        except OSError:
            continue
    return []


def _save_update_cache(cache_entry: dict[str, Any]) -> None:
    try:
        cur = load_kvhawk_config()
        cur["update_check"] = cache_entry
        _atomic_write_json(_config_path(), cur)
    except Exception:
        pass


def check_for_updates(*, force: bool = False, use_cache: bool = True, now_ts: float | None = None) -> dict[str, Any]:
    """Check PyPI + GitHub releases (3s timeout, 24h cached in config.json). Never raises offline."""
    now = float(now_ts) if now_ts is not None else __import__("time").time()
    cfg = load_kvhawk_config()
    cached = cfg.get("update_check") if isinstance(cfg.get("update_check"), dict) else None

    if use_cache and not force and isinstance(cached, dict):
        checked_at = cached.get("checked_at")
        if isinstance(checked_at, (int, float)) and (now - float(checked_at)) < UPDATE_CACHE_TTL_S:
            latest_c = str(cached.get("latest_version") or __version__)
            return {
                "ok": True,
                "current_version": __version__,
                "latest_version": latest_c,
                "update_available": _is_newer_version(latest_c, __version__),
                "release_notes": list(cached.get("release_notes") or []),
                "notes_source": cached.get("notes_source") or "cache",
                "cached": True,
                "checked_iso": cached.get("checked_iso"),
                "offline": bool(cached.get("offline", False)),
            }

    pypi_data = _fetch_json(PYPI_URL, timeout_s=HTTP_TIMEOUT_S)
    gh_data = _fetch_json(GITHUB_RELEASE_URL, timeout_s=HTTP_TIMEOUT_S)

    latest_ver: str | None = None
    if isinstance(pypi_data, dict):
        info = pypi_data.get("info")
        if isinstance(info, dict) and info.get("version"):
            latest_ver = str(info["version"]).strip()

    gh_tag = str(gh_data.get("tag_name") or "").strip().lstrip("vV") if isinstance(gh_data, dict) else ""
    if not latest_ver and gh_tag:
        latest_ver = gh_tag

    offline = pypi_data is None and gh_data is None
    if not latest_ver:
        latest_ver = __version__

    notes: list[str] = []
    notes_source = "none"
    if isinstance(gh_data, dict) and gh_data.get("body"):
        notes = _extract_bullets(str(gh_data["body"]))
        if notes:
            notes_source = "github"
    if not notes:
        notes = _read_local_changelog_notes()
        if notes:
            notes_source = "changelog"

    checked_iso = datetime.now(timezone.utc).isoformat()
    cache_entry = {
        "checked_at": now,
        "checked_iso": checked_iso,
        "current_version": __version__,
        "latest_version": latest_ver,
        "release_notes": notes,
        "notes_source": notes_source,
        "offline": offline,
    }
    _save_update_cache(cache_entry)

    return {
        "ok": True,
        "current_version": __version__,
        "latest_version": latest_ver,
        "update_available": _is_newer_version(latest_ver, __version__),
        "release_notes": notes,
        "notes_source": notes_source,
        "cached": False,
        "checked_iso": checked_iso,
        "offline": offline,
    }


def format_inline_update_notice() -> str | None:
    """Return a 1-line non-intrusive update banner from cached config.json if newer version exists."""
    cfg = load_kvhawk_config()
    uc = cfg.get("update_check")
    if not isinstance(uc, dict):
        return None
    latest = str(uc.get("latest_version") or "").strip()
    if _is_newer_version(latest, __version__):
        return f"Update available: v{latest} (current v{__version__}) - run 'kvhawk update' for What's New & upgrade."
    return None


def run_update(*, check_only: bool = False) -> dict[str, Any]:
    """Check latest release notes and optionally upgrade via `pip install -U kvhawk`."""
    info = check_for_updates(force=True, use_cache=False)
    pip_cmd = [sys.executable, "-m", "pip", "install", "-U", "kvhawk"]
    res = dict(info)
    res["check_only"] = bool(check_only)
    res["pip_command"] = " ".join(pip_cmd)
    res["ran_upgrade"] = False
    res["pip_returncode"] = None

    if not check_only:
        proc = subprocess.run(pip_cmd, capture_output=True, text=True, timeout=180)
        res["ran_upgrade"] = True
        res["pip_returncode"] = int(proc.returncode)
        res["pip_stdout"] = (proc.stdout or "")[-2000:]
        res["pip_stderr"] = (proc.stderr or "")[-2000:]
        res["ok"] = proc.returncode == 0
    return res
