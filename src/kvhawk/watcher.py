"""Debounced inotify filesystem watcher with `.git/index.lock` guard and atomic-save coalescing."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any

try:
    from watchdog.events import FileSystemEvent, FileSystemEventHandler
    from watchdog.observers import Observer
except ImportError:  # pragma: no cover - optional for headless/training containers
    FileSystemEvent = Any  # type: ignore[misc,assignment]
    FileSystemEventHandler = object  # type: ignore[misc,assignment]
    Observer = None  # type: ignore[misc,assignment]

from .git_layers import git_lock_active


def _is_git_trigger_path(rel_posix: str) -> bool:
    if not rel_posix.startswith(".git/"):
        return False
    return (
        rel_posix in (".git/HEAD", ".git/index", ".git/packed-refs", ".git/MERGE_HEAD", ".git/REBASE_HEAD", ".git/index.lock")
        or rel_posix.startswith(".git/refs/")
    )


class _DebouncedEventHandler(FileSystemEventHandler):
    def __init__(self, watcher: "WorkspaceWatcher"):
        super().__init__()
        self._watcher = watcher

    def _queue_path(self, raw_path: str | bytes, is_dir: bool, is_lock_release: bool = False):
        if is_dir:
            return
        p_str = raw_path.decode("utf-8", errors="replace") if isinstance(raw_path, bytes) else raw_path
        self._watcher._enqueue(p_str, is_lock_release=is_lock_release)

    def on_created(self, event: FileSystemEvent):
        self._queue_path(event.src_path, event.is_directory)

    def on_modified(self, event: FileSystemEvent):
        self._queue_path(event.src_path, event.is_directory)

    def on_deleted(self, event: FileSystemEvent):
        p_str = event.src_path.decode("utf-8", errors="replace") if isinstance(event.src_path, bytes) else event.src_path
        self._queue_path(p_str, event.is_directory, is_lock_release=p_str.endswith("index.lock"))

    def on_moved(self, event: FileSystemEvent):
        self._queue_path(event.src_path, event.is_directory)
        dest = getattr(event, "dest_path", None)
        if dest:
            self._queue_path(dest, event.is_directory, is_lock_release=str(dest).endswith("index.lock"))


class WorkspaceWatcher:
    """Coalesces editor atomic write/rename bursts and pauses indexing during `.git/index.lock`."""

    def __init__(self, workspace: Any, repo_root: Path, debounce_ms: int = 75):
        self.workspace = workspace
        self.repo_root = Path(repo_root).resolve()
        self.debounce_s = max(0.02, float(debounce_ms) / 1000.0)
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop_evt = threading.Event()
        self._pending_paths: set[str] = set()
        self._git_dirty = False
        self._next_flush = 0.0
        self._observer: Any = None
        self._worker: threading.Thread | None = None

        self.active = False
        self.lock_pauses = 0
        self.flushed_batches = 0
        self.git_syncs = 0
        self.last_patch_ms = 0.0
        self.last_patched_path: str | None = None
        self.errors = 0
        self.last_error: str | None = None

    def _to_rel(self, abs_or_raw: str) -> str | None:
        try:
            rel = Path(abs_or_raw).resolve().relative_to(self.repo_root).as_posix()
            return rel
        except Exception:
            try:
                p_norm = abs_or_raw.replace("\\", "/")
                root_norm = self.repo_root.as_posix().rstrip("/") + "/"
                if p_norm.startswith(root_norm):
                    return p_norm[len(root_norm) :]
            except Exception:
                pass
            return None

    def _enqueue(self, raw_path: str, is_lock_release: bool = False):
        rel = self._to_rel(raw_path)
        if not rel or rel.startswith(".kvhawk/") or rel == ".kvhawk":
            return
        now = time.monotonic()
        with self._lock:
            if rel.startswith(".git/"):
                if _is_git_trigger_path(rel) or is_lock_release:
                    self._git_dirty = True
                else:
                    return
            else:
                self._pending_paths.add(rel)
            self._next_flush = now + self.debounce_s
            self._wakeup.set()

    def start(self):
        if self.active:
            return
        if Observer is None:
            raise ImportError("watchdog is required to start WorkspaceWatcher")
        self._stop_evt.clear()
        obs = Observer()
        obs.schedule(_DebouncedEventHandler(self), str(self.repo_root), recursive=True)
        obs.start()
        self._observer = obs
        self._worker = threading.Thread(target=self._run_loop, name="kvhawk-watcher", daemon=True)
        self._worker.start()
        self.active = True

    def stop(self):
        self._stop_evt.set()
        self._wakeup.set()
        if self._observer is not None:
            try:
                self._observer.stop()
                self._observer.join(timeout=1.5)
            except Exception:
                pass
            self._observer = None
        if self._worker is not None:
            self._worker.join(timeout=1.5)
            self._worker = None
        self.active = False

    def _run_loop(self):
        while not self._stop_evt.is_set():
            try:
                self._wakeup.wait(timeout=0.05)
                self._wakeup.clear()
                if self._stop_evt.is_set():
                    break

                with self._lock:
                    has_work = bool(self._pending_paths or self._git_dirty)
                    wait_s = self._next_flush - time.monotonic()

                if not has_work:
                    continue
                if wait_s > 0.0:
                    if self._stop_evt.wait(timeout=min(wait_s, 0.1)):
                        break
                    continue

                if (self.repo_root / ".git").exists() and git_lock_active(self.repo_root):
                    self.lock_pauses += 1
                    with self._lock:
                        self._next_flush = time.monotonic() + 0.05
                    self._stop_evt.wait(timeout=0.04)
                    continue

                with self._lock:
                    paths = sorted(self._pending_paths)
                    do_git = self._git_dirty
                    self._pending_paths.clear()
                    self._git_dirty = False

                if do_git and getattr(self.workspace, "git_layers_enabled", False):
                    try:
                        self.workspace.sync_git_state()
                        self.git_syncs += 1
                        self.flushed_batches += 1
                    except Exception as exc:
                        self.errors += 1
                        self.last_error = f"git_sync: {exc}"
                        sys.stderr.write(f"[kvhawk-watcher] git sync error (continuing): {exc}\n")
                    continue

                for rel in paths:
                    if self._stop_evt.is_set():
                        break
                    if (self.repo_root / ".git").exists() and git_lock_active(self.repo_root):
                        with self._lock:
                            self._pending_paths.update(paths)
                            self._next_flush = time.monotonic() + 0.05
                        self.lock_pauses += 1
                        break
                    # Skip temporary editor backup files that don't exist or are swap/tmp files
                    base = rel.rsplit("/", 1)[-1]
                    if base.endswith("~") or (base.startswith(".") and (base.endswith(".swp") or base.endswith(".tmp"))):
                        continue
                    if not (self.repo_root / rel).exists() and rel not in self.workspace.file_to_bids:
                        continue
                    try:
                        res = self.workspace.patch_file(rel)
                        if not res.get("skipped_reason"):
                            self.last_patch_ms = float(res.get("total_ms", 0.0))
                            self.last_patched_path = rel
                    except Exception as exc:
                        self.errors += 1
                        self.last_error = f"{rel}: {exc}"
                        sys.stderr.write(f"[kvhawk-watcher] patch error on {rel!r} (continuing): {exc}\n")
                self.flushed_batches += 1
            except Exception as exc:
                self.errors += 1
                self.last_error = f"watcher_loop: {exc}"
                sys.stderr.write(f"[kvhawk-watcher] loop error (continuing): {exc}\n")
                self._stop_evt.wait(timeout=0.1)

    def stats(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "debounce_ms": round(self.debounce_s * 1000.0, 1),
            "lock_pauses": self.lock_pauses,
            "flushed_batches": self.flushed_batches,
            "git_syncs": self.git_syncs,
            "last_patch_ms": self.last_patch_ms,
            "last_patched_path": self.last_patched_path,
            "errors": self.errors,
            "last_error": self.last_error,
        }
