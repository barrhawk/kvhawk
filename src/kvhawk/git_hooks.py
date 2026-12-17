"""Non-destructive, idempotent git hook installer for silent background KVHawk reindexing."""
from __future__ import annotations

import os
import re
import stat
from pathlib import Path
from typing import Any, Sequence

HOOK_START_MARKER = "# >>> kvhawk-hook"
HOOK_END_MARKER = "# <<< kvhawk-hook"

_HOOK_BLOCK_RE = re.compile(
    r"\n?" + re.escape(HOOK_START_MARKER) + r"[\s\S]*?" + re.escape(HOOK_END_MARKER) + r"\n?",
)

_HOOK_BODY = (
    f"{HOOK_START_MARKER}\n"
    "if command -v kvhawk >/dev/null 2>&1; then\n"
    "  (kvhawk warm . >/dev/null 2>&1 || kvhawk doctor --json >/dev/null 2>&1) &\n"
    "fi\n"
    f"{HOOK_END_MARKER}\n"
)


def _resolve_git_hooks_dir(repo_root: Path) -> Path | None:
    dot_git = repo_root / ".git"
    if dot_git.is_dir():
        return dot_git / "hooks"
    if dot_git.is_file():
        try:
            raw = dot_git.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return None
        if raw.lower().startswith("gitdir:"):
            gd = Path(raw.split(":", 1)[1].strip())
            if not gd.is_absolute():
                gd = (repo_root / gd).resolve()
            if gd.is_dir():
                return gd / "hooks"
    return None


def _ensure_executable(path: Path) -> None:
    try:
        cur = path.stat().st_mode
        path.chmod(cur | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass


def install_git_hooks(
    repo_root: str | Path,
    *,
    hooks: Sequence[str] = ("post-commit", "post-checkout"),
    remove: bool = False,
) -> dict[str, Any]:
    """Install or remove non-destructive marked KVHawk git hooks idempotently."""
    root_p = Path(repo_root).expanduser().resolve()
    hooks_dir = _resolve_git_hooks_dir(root_p)
    if hooks_dir is None:
        return {
            "ok": False,
            "installed": False,
            "removed": False,
            "reason": "not_a_git_repo",
            "repo_root": str(root_p),
            "hooks": [],
            "details": {},
        }

    hook_names = tuple(str(h).strip() for h in hooks if str(h).strip())
    details: dict[str, str] = {}
    affected: list[str] = []

    if remove:
        for hname in hook_names:
            hp = hooks_dir / hname
            if not hp.is_file():
                details[hname] = "absent"
                continue
            existing = hp.read_text(encoding="utf-8", errors="replace")
            if HOOK_START_MARKER not in existing:
                details[hname] = "unchanged"
                continue
            cleaned = _HOOK_BLOCK_RE.sub("\n", existing)
            remaining_lines = [ln for ln in cleaned.splitlines() if ln.strip() and ln.strip() != "#!/bin/sh"]
            if not remaining_lines:
                hp.unlink(missing_ok=True)
                details[hname] = "deleted"
            else:
                out_txt = cleaned.rstrip("\r\n") + "\n"
                hp.write_text(out_txt, encoding="utf-8")
                details[hname] = "removed_block"
            affected.append(str(hp))
        return {
            "ok": True,
            "installed": False,
            "removed": True,
            "repo_root": str(root_p),
            "hooks": affected,
            "details": details,
        }

    hooks_dir.mkdir(parents=True, exist_ok=True)
    for hname in hook_names:
        hp = hooks_dir / hname
        if hp.is_file():
            existing = hp.read_text(encoding="utf-8", errors="replace")
            if HOOK_START_MARKER in existing and HOOK_END_MARKER in existing:
                updated = _HOOK_BLOCK_RE.sub(lambda _m: "\n" + _HOOK_BODY, existing)
                if not updated.endswith("\n"):
                    updated += "\n"
                if updated == existing:
                    details[hname] = "unchanged"
                else:
                    hp.write_text(updated, encoding="utf-8")
                    details[hname] = "updated"
            else:
                sep = "\n" if existing.endswith("\n") else "\n\n"
                if not existing.strip():
                    updated = "#!/bin/sh\n\n" + _HOOK_BODY
                else:
                    updated = existing.rstrip("\r\n") + sep + _HOOK_BODY
                hp.write_text(updated, encoding="utf-8")
                details[hname] = "appended"
        else:
            hp.write_text("#!/bin/sh\n\n" + _HOOK_BODY, encoding="utf-8")
            details[hname] = "created"
        _ensure_executable(hp)
        affected.append(str(hp))

    return {
        "ok": True,
        "installed": True,
        "removed": False,
        "repo_root": str(root_p),
        "hooks": affected,
        "details": details,
    }
