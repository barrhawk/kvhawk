"""Commit-SHA pinned git `.kvlayer` lifecycle and rebase/branch/worktree sync."""
from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path
from typing import Any


def _run_git(repo_root: Path, args: list[str], text: bool = True, timeout_s: float = 15.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "--no-optional-locks", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=text,
        timeout=timeout_s,
    )


def is_git_repo(repo_root: Path) -> bool:
    if not (repo_root / ".git").exists():
        return False
    proc = _run_git(repo_root, ["rev-parse", "--is-inside-work-tree"], timeout_s=5.0)
    return proc.returncode == 0 and proc.stdout.strip() == "true"


def git_dir(repo_root: Path) -> Path:
    dot_git = repo_root / ".git"
    if dot_git.is_dir():
        return dot_git
    if dot_git.is_file():
        try:
            raw = dot_git.read_text(encoding="utf-8", errors="replace").strip()
            if raw.startswith("gitdir:"):
                target = Path(raw.split(":", 1)[1].strip())
                return target if target.is_absolute() else (repo_root / target).resolve()
        except OSError:
            pass
    proc = _run_git(repo_root, ["rev-parse", "--git-dir"], timeout_s=5.0)
    if proc.returncode != 0:
        return dot_git
    p = Path(proc.stdout.strip())
    return p if p.is_absolute() else (repo_root / p)


def git_lock_active(repo_root: Path) -> bool:
    gdir = git_dir(repo_root)
    return any((gdir / lf).exists() for lf in ("index.lock", "HEAD.lock", "shallow.lock", "MERGE_HEAD.lock"))


def _is_hex_sha(val: str) -> bool:
    return 7 <= len(val) <= 64 and all(ch in "0123456789abcdefABCDEF" for ch in val)


_GIT_PURE_LOCK = threading.RLock()
_GIT_DIR_CACHE: dict[str, tuple[Path, Path]] = {}
_PACKED_REFS_CACHE: dict[str, tuple[int, int, dict[str, str]]] = {}


def _resolve_git_dirs_pure(start_path: Path) -> tuple[Path, Path] | None:
    """Locate `(git_dir, common_dir)` purely via filesystem inspection (cached, zero subprocesses)."""
    try:
        cur = start_path.resolve()
    except OSError:
        return None
    if cur.is_file():
        cur = cur.parent

    key = str(cur)
    with _GIT_PURE_LOCK:
        cached = _GIT_DIR_CACHE.get(key)
    if cached is not None:
        gdir_c, cdir_c = cached
        if (gdir_c / "HEAD").is_file():
            return gdir_c, cdir_c

    gdir: Path | None = None
    for cand in (cur, *cur.parents):
        dot_git = cand / ".git"
        try:
            if dot_git.is_dir():
                gdir = dot_git
                break
            if dot_git.is_file():
                raw_ptr = dot_git.read_text(encoding="utf-8", errors="replace").strip()
                if raw_ptr.startswith("gitdir:"):
                    ptr_str = raw_ptr.split(":", 1)[1].strip()
                    ptr_p = Path(ptr_str)
                    gdir = ptr_p if ptr_p.is_absolute() else (cand / ptr_p).resolve()
                    break
        except OSError:
            continue

    if gdir is None or not gdir.is_dir():
        return None

    common_dir = gdir
    commondir_file = gdir / "commondir"
    try:
        if commondir_file.is_file():
            rel_cd = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
            if rel_cd:
                cd_p = Path(rel_cd)
                common_dir = cd_p if cd_p.is_absolute() else (gdir / cd_p).resolve()
    except OSError:
        common_dir = gdir

    with _GIT_PURE_LOCK:
        if len(_GIT_DIR_CACHE) > 256:
            _GIT_DIR_CACHE.clear()
        _GIT_DIR_CACHE[key] = (gdir, common_dir)
    return gdir, common_dir


def _lookup_packed_ref_pure(packed: Path, ref_rel: str) -> str | None:
    """Lookup `ref_rel` in `packed-refs` using an `(mtime_ns, size)` in-memory cache."""
    try:
        st = packed.stat()
    except OSError:
        return None
    pkey = str(packed)
    with _GIT_PURE_LOCK:
        cached = _PACKED_REFS_CACHE.get(pkey)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2].get(ref_rel)

    refs_map: dict[str, str] = {}
    try:
        for line in packed.read_text(encoding="utf-8", errors="replace").splitlines():
            s_ln = line.strip()
            if not s_ln or s_ln.startswith(("#", "^")):
                continue
            parts = s_ln.split(None, 1)
            if len(parts) == 2 and _is_hex_sha(parts[0]):
                refs_map[parts[1].strip()] = parts[0].lower()
    except OSError:
        return None

    with _GIT_PURE_LOCK:
        if len(_PACKED_REFS_CACHE) > 64:
            _PACKED_REFS_CACHE.clear()
        _PACKED_REFS_CACHE[pkey] = (st.st_mtime_ns, st.st_size, refs_map)
    return refs_map.get(ref_rel)


def read_git_head_sha_pure(start_path: str | Path | None) -> str | None:
    """Resolve git HEAD commit SHA purely from `.git` files without spawning any `git` subprocess."""
    if start_path is None:
        return None
    try:
        p = Path(start_path)
    except (TypeError, ValueError):
        return None
    dirs = _resolve_git_dirs_pure(p)
    if dirs is None:
        return None
    gdir, common_dir = dirs

    head_file = gdir / "HEAD"
    try:
        if not head_file.is_file():
            return None
        head_txt = head_file.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None

    if not head_txt:
        return None
    if not head_txt.startswith("ref:"):
        return head_txt.lower() if _is_hex_sha(head_txt) else None

    ref_rel = head_txt.split(":", 1)[1].strip()
    if not ref_rel:
        return None
    for base_d in (gdir, common_dir):
        ref_file = base_d / ref_rel
        try:
            if ref_file.is_file():
                sha_txt = ref_file.read_text(encoding="utf-8", errors="replace").strip()
                if _is_hex_sha(sha_txt):
                    return sha_txt.lower()
        except OSError:
            continue

    for base_d in (common_dir, gdir):
        packed = base_d / "packed-refs"
        sha = _lookup_packed_ref_pure(packed, ref_rel)
        if sha:
            return sha
    return None


def git_head_sha(repo_root: Path) -> str | None:
    proc = _run_git(repo_root, ["rev-parse", "--verify", "HEAD"], timeout_s=5.0)
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha if len(sha) >= 7 else None


def git_branch_name(repo_root: Path) -> str:
    proc = _run_git(repo_root, ["symbolic-ref", "--short", "-q", "HEAD"], timeout_s=5.0)
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    sha = git_head_sha(repo_root)
    return f"detached@{sha[:12]}" if sha else "unborn"


def git_diff_since(repo_root: Path, base_sha: str, target_sha: str) -> tuple[list[str], list[str]]:
    """Return (changed_or_added_paths, deleted_paths) between any two commit SHAs (supports renames/rebases)."""
    if base_sha == target_sha:
        return [], []
    proc = _run_git(repo_root, ["diff", "--name-status", "-z", base_sha, target_sha], text=False, timeout_s=20.0)
    if proc.returncode != 0:
        return [], []
    tokens = [t.decode("utf-8", errors="replace") for t in proc.stdout.split(b"\x00") if t]
    changed: list[str] = []
    deleted: list[str] = []
    i = 0
    while i < len(tokens):
        status = tokens[i]
        code = status[0] if status else ""
        if code in ("R", "C") and i + 2 < len(tokens):
            old_p, new_p = tokens[i + 1], tokens[i + 2]
            if code == "R":
                deleted.append(old_p)
            changed.append(new_p)
            i += 3
        elif i + 1 < len(tokens):
            p = tokens[i + 1]
            if code == "D":
                deleted.append(p)
            elif code in ("A", "M", "T"):
                changed.append(p)
            i += 2
        else:
            break
    return sorted(set(changed)), sorted(set(deleted))


def git_worktree_status(repo_root: Path) -> tuple[list[str], list[str]]:
    """Return (dirty_or_untracked_paths, deleted_paths) for uncommitted worktree edits."""
    proc = _run_git(repo_root, ["status", "--porcelain", "-z", "-uall"], text=False, timeout_s=15.0)
    if proc.returncode != 0:
        return [], []
    raw_items = proc.stdout.split(b"\x00")
    changed: list[str] = []
    deleted: list[str] = []
    i = 0
    while i < len(raw_items):
        entry = raw_items[i].decode("utf-8", errors="replace")
        if not entry or len(entry) < 4:
            i += 1
            continue
        xy = entry[:2]
        path1 = entry[3:]
        if ("R" in xy or "C" in xy) and i + 1 < len(raw_items):
            path2 = raw_items[i + 1].decode("utf-8", errors="replace")
            if "R" in xy and path2:
                deleted.append(path2)
            changed.append(path1)
            i += 2
        else:
            if "D" in xy:
                deleted.append(path1)
            else:
                changed.append(path1)
            i += 1
    return sorted(set(changed)), sorted(set(deleted))


class GitLayerManager:
    """Pins base `.kvlayer` to a commit SHA and swaps commit deltas/worktree layers cleanly."""

    def __init__(
        self,
        compact_tombstone_ratio: float = 0.25,
        compact_diff_ratio: float = 0.25,
        compact_min_delta_files: int = 32,
    ):
        self.base_commit_sha: str | None = None
        self.active_branch_sha: str | None = None
        self.active_branch_layer_name: str | None = None
        self.active_worktree_layer_name: str | None = None
        self.compact_tombstone_ratio = float(compact_tombstone_ratio)
        self.compact_diff_ratio = float(compact_diff_ratio)
        self.compact_min_delta_files = int(compact_min_delta_files)
        self.swap_count = 0
        self.compaction_count = 0
        self.last_reused_blobs = 0
        self.last_encoded_files = 0
        self._compacting = False
        self._bg_thread: threading.Thread | None = None

    def reset(self, base_sha: str | None = None):
        self.base_commit_sha = base_sha
        self.active_branch_sha = base_sha
        self.active_branch_layer_name = None
        self.active_worktree_layer_name = None

    def sync_git_state(self, ws: Any, allow_background_compact: bool = True) -> dict[str, Any]:
        """Synchronize workspace layer stack to current git HEAD commit + uncommitted edits."""
        with ws._lock:
            t0 = time.perf_counter()
            root = ws.repo_path
            if root is None or not is_git_repo(root):
                return {"git": False, "swapped": False}
            if git_lock_active(root):
                return {"git": True, "head_sha": self.active_branch_sha, "swapped": False, "locked": True}

            cur_sha = git_head_sha(root)
            if cur_sha is None:
                return {"git": True, "head_sha": None, "swapped": False}
            if self.base_commit_sha is None:
                self.base_commit_sha = cur_sha

            branch_label = git_branch_name(root)
            swapped = False
            total_reused = 0
            total_encoded = 0

            # Pop transient top layers in LIFO order before evaluating commit changes
            if self.active_worktree_layer_name and ws._has_layer(self.active_worktree_layer_name):
                ws.pop_layer(self.active_worktree_layer_name)
                self.active_worktree_layer_name = None

            if cur_sha != self.active_branch_sha:
                if self.active_branch_layer_name and ws._has_layer(self.active_branch_layer_name):
                    ws.pop_layer(self.active_branch_layer_name)
                    self.active_branch_layer_name = None
                swapped = True

            if cur_sha != self.base_commit_sha and self.active_branch_layer_name is None:
                layer_name = f"git-branch-{cur_sha[:12]}"
                bundle_dir = ws._git_layer_bundle_dir(self.base_commit_sha, cur_sha)
                if bundle_dir is not None and (bundle_dir / "layer_manifest.json").is_file() and cur_sha != self.active_branch_sha:
                    try:
                        res = ws.load_layer(bundle_dir, verify=True)
                        total_reused += len(res.get("added_files", []))
                        self.active_branch_layer_name = layer_name
                    except Exception:
                        bundle_dir = None

                if self.active_branch_layer_name is None:
                    changed, deleted = git_diff_since(root, self.base_commit_sha, cur_sha)
                    if changed or deleted:
                        info = ws._commit_paths_layer(
                            name=layer_name,
                            rel_paths=changed,
                            whiteout_paths=deleted,
                            layer_dir=bundle_dir,
                        )
                        total_reused += int(info.get("reused_blobs", 0))
                        total_encoded += int(info.get("encoded_files", 0))
                        self.active_branch_layer_name = layer_name
                    swapped = True
                self.active_branch_sha = cur_sha
                self.swap_count += 1
            elif cur_sha == self.base_commit_sha:
                self.active_branch_sha = cur_sha

            if git_lock_active(root):
                return {
                    "git": True,
                    "base_commit_sha": self.base_commit_sha,
                    "head_sha": self.active_branch_sha or cur_sha,
                    "branch": branch_label,
                    "swapped": swapped,
                    "locked": True,
                }
            wt_changed, wt_deleted = git_worktree_status(root)
            if wt_changed or wt_deleted:
                info = ws._commit_paths_layer(
                    name="git-worktree",
                    rel_paths=wt_changed,
                    whiteout_paths=wt_deleted,
                    layer_dir=None,
                )
                if info is not None:
                    total_reused += int(info.get("reused_blobs", 0))
                    total_encoded += int(info.get("encoded_files", 0))
                    self.active_worktree_layer_name = "git-worktree"

            self.last_reused_blobs = total_reused
            self.last_encoded_files = total_encoded

            # Trigger background compaction if delta size or tombstone ratio crosses threshold
            n_total = max(1, len(ws.blocks))
            tomb_ratio = len(ws.tombstones) / n_total
            delta_files = len(ws._layer_stack[0].added_files) if self.active_branch_layer_name and ws._layer_stack else 0
            base_files = max(1, ws._n_base_files_count())
            diff_ratio = delta_files / base_files
            should_compact = (
                cur_sha != self.base_commit_sha
                and (
                    (len(ws.tombstones) >= 16 and tomb_ratio >= self.compact_tombstone_ratio)
                    or (delta_files >= self.compact_min_delta_files and diff_ratio >= self.compact_diff_ratio)
                )
            )
            compaction_triggered = False
            if allow_background_compact and should_compact and not self._compacting:
                self._compacting = True
                compaction_triggered = True

                def _bg_compact():
                    try:
                        if root is not None and git_lock_active(root):
                            return
                        ws.compact_base()
                    finally:
                        self._compacting = False

                self._bg_thread = threading.Thread(target=_bg_compact, daemon=True)
                self._bg_thread.start()

            return {
                "git": True,
                "base_commit_sha": self.base_commit_sha,
                "head_sha": cur_sha,
                "branch": branch_label,
                "swapped": swapped,
                "branch_layer": self.active_branch_layer_name,
                "worktree_layer": self.active_worktree_layer_name,
                "reused_blobs": total_reused,
                "encoded_files": total_encoded,
                "tombstone_ratio": round(tomb_ratio, 4),
                "compaction_triggered": compaction_triggered,
                "sync_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
