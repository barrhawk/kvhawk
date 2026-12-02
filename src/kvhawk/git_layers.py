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
