"""Monorepo pinned scope management (`.kvhawk/scopes.json`, pure stdlib, zero PyTorch)."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

SCOPES_SCHEMA = "kvhawk.scopes/v1"
SCOPES_REL_PATH = Path(".kvhawk") / "scopes.json"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def normalize_scope_path(repo_root: str | Path, scope_path: str | Path) -> str:
    """Normalize a repo-relative scope prefix (`packages/auth`), rejecting escapes outside repo_root."""
    root = Path(repo_root).expanduser().resolve()
    raw = str(scope_path).strip().replace("\\", "/")
    if not raw:
        raise ValueError("Scope path cannot be empty")
    cand = Path(raw)
    if cand.is_absolute():
        resolved = cand.resolve()
        try:
            rel = resolved.relative_to(root).as_posix()
        except ValueError as exc:
            raise ValueError(f"Scope path {scope_path!r} escapes repository root {root}") from exc
    else:
        parts: list[str] = []
        for seg in raw.split("/"):
            if not seg or seg == ".":
                continue
            if seg == "..":
                raise ValueError(f"Scope path {scope_path!r} cannot contain '..'")
            parts.append(seg)
        rel = "/".join(parts)
    rel = rel.strip("/")
    if not rel or rel == ".":
        raise ValueError(f"Scope path {scope_path!r} must name a subdirectory or file inside repo root")
    return rel


def load_repo_scopes(repo_root: str | Path | None) -> list[str]:
    """Load pinned monorepo scopes from `<repo_root>/.kvhawk/scopes.json`."""
    if repo_root is None:
        return []
    root = Path(repo_root).expanduser()
    cfg = root / SCOPES_REL_PATH
    if not cfg.is_file():
        return []
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
    except Exception:
        return []
    raw_scopes = data.get("scopes") if isinstance(data, dict) else (data if isinstance(data, list) else [])
    if not isinstance(raw_scopes, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_scopes:
        s = str(item or "").strip().replace("\\", "/").strip("/")
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def save_repo_scopes(repo_root: str | Path, scopes: Sequence[str]) -> Path:
    root = Path(repo_root).expanduser().resolve()
    cfg = root / SCOPES_REL_PATH
    deduped: list[str] = []
    seen: set[str] = set()
    for item in scopes:
        s = str(item or "").strip().replace("\\", "/").strip("/")
        if s and s not in seen:
            seen.add(s)
            deduped.append(s)
    _atomic_write_json(cfg, {"schema": SCOPES_SCHEMA, "scopes": deduped})
    return cfg


def add_repo_scope(repo_root: str | Path, scope_path: str | Path) -> dict[str, Any]:
    root = Path(repo_root).expanduser().resolve()
    norm = normalize_scope_path(root, scope_path)
    scopes = load_repo_scopes(root)
    added = norm not in scopes
    if added:
        scopes.append(norm)
    cfg = save_repo_scopes(root, scopes)
    return {
        "ok": True,
        "action": "add",
        "scope": norm,
        "added": added,
        "scopes": scopes,
        "config_path": str(cfg),
        "exists": (root / norm).exists(),
    }


def remove_repo_scope(repo_root: str | Path, scope_path: str | Path) -> dict[str, Any]:
    root = Path(repo_root).expanduser().resolve()
    norm = normalize_scope_path(root, scope_path)
    scopes = load_repo_scopes(root)
    removed = norm in scopes
    new_scopes = [s for s in scopes if s != norm]
    cfg = save_repo_scopes(root, new_scopes)
    return {
        "ok": True,
        "action": "rm",
        "scope": norm,
        "removed": removed,
        "scopes": new_scopes,
        "config_path": str(cfg),
    }


def list_repo_scopes(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).expanduser().resolve()
    scopes = load_repo_scopes(root)
    return {
        "ok": True,
        "action": "list",
        "repo_path": str(root),
        "scopes": scopes,
        "config_path": str(root / SCOPES_REL_PATH),
    }


def path_matches_scopes(rel_path: str, scopes: Sequence[str]) -> bool:
    """Return True if `rel_path` lies within any pinned scope prefix."""
    if not scopes or not rel_path:
        return False
    norm = str(rel_path).replace("\\", "/").lstrip("./").strip("/")
    if not norm:
        return False
    for s in scopes:
        sc = str(s).replace("\\", "/").lstrip("./").strip("/")
        if not sc:
            continue
        if norm == sc or norm.startswith(sc + "/"):
            return True
    return False
