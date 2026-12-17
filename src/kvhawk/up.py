"""`kvhawk up <repo>` -- Single-command local developer gateway + verified `.kvimage`/`.kvlayer` live runtime.

Reuses KVHawk's core modules (`KVImageStore`, `KVHawkWorkspace`, `server.create_server`,
`UnifiedAIGateway`, `IgnoreFirewall`, `git_lock_active`) with ZERO `torch`/`triton`/`transformers`
imports at startup.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .firewall import IgnoreFirewall, redact_secrets, redact_secrets_in_obj
from .gateway import GatewayConfig, UnifiedAIGateway
from .git_layers import git_lock_active
from .gpu_live_backend import DEFAULT_GPU_MODEL_ID, Live3BitRepoServer
from .images import (
    KVIMAGE_FORMAT_VERSION,
    KVImageStore,
    _atomic_write_bytes,
    check_image_compatibility,
)
from .server import DEFAULT_MAX_CONCURRENT_REQUESTS, _completion_to_sse_chunks, create_server
from .workspace import BINARY_EXTS, KVHawkWorkspace, _iter_repo_files

DEFAULT_UP_HOST = "127.0.0.1"
DEFAULT_UP_PORT = 8742
DEFAULT_UPSTREAM_PRICE_IN = 3.00
DEFAULT_UPSTREAM_PRICE_OUT = 15.00
DEFAULT_UPSTREAM_API_KEY_ENV = "OPENAI_API_KEY"
UP_STATE_FILENAME = "up_state.json"


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch Environment Auto-Detection
# ---------------------------------------------------------------------------
def detect_environment() -> dict[str, Any]:
    """Probe CPU / optional CUDA GPU / ONNX / Tree-sitter without importing torch."""
    gpus: list[dict[str, str]] = []
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if parts:
                        gpus.append({
                            "name": parts[0],
                            "memory": parts[1] if len(parts) > 1 else "unknown",
                        })
        except Exception:
            pass

    has_onnx = importlib.util.find_spec("onnxruntime") is not None
    has_ts = importlib.util.find_spec("tree_sitter") is not None
    has_watchdog = importlib.util.find_spec("watchdog") is not None
    cuda_available = len(gpus) > 0

    return {
        "os": platform.system().lower(),
        "arch": platform.machine(),
        "cpu_count": int(os.cpu_count() or 1),
        "cuda_available": cuda_available,
        "gpus": gpus,
        "has_onnxruntime": has_onnx,
        "has_tree_sitter": has_ts,
        "has_watchdog": has_watchdog,
        "recommended_tier": "tier_b_gpu_capable" if cuda_available else "tier_a_cpu_zero_pytorch",
    }


# ---------------------------------------------------------------------------
# 2. Client Config Snippet Generator (Claude Code, Cline/Continue, Aider)
# ---------------------------------------------------------------------------
def build_client_configs(
    *,
    repo_path: Path,
    host: str,
    port: int,
    model_id: str = "kvhawk-managed-hybrid",
) -> dict[str, Any]:
    """Return structured and paste-ready client configuration snippets."""
    base_url = f"http://{host}:{port}/v1"
    repo_str = str(repo_path.resolve())

    claude_mcp_json = {
        "mcpServers": {
            "kvhawk": {
                "command": "kvhawk-mcp",
                "args": [repo_str, "--mode", "lexical"],
            }
        }
    }
    claude_cli = f"claude mcp add kvhawk -- kvhawk-mcp {repo_str} --mode lexical"

    cline_config = {
        "apiProvider": "openai",
        "openAiBaseUrl": base_url,
        "openAiApiKey": "kvhawk-local",
        "openAiModelId": model_id,
    }
    continue_config = {
        "models": [
            {
                "title": "KVHawk Local Hybrid Gateway",
                "provider": "openai",
                "model": model_id,
                "apiBase": base_url,
                "apiKey": "kvhawk-local",
            }
        ]
    }
    aider_cmd = (
        f"aider --openai-api-base {base_url} "
        f"--openai-api-key kvhawk-local "
        f"--model openai/{model_id}"
    )

    return {
        "base_url": base_url,
        "endpoints": {
            "health": f"http://{host}:{port}/health",
            "models": f"{base_url}/models",
            "chat_completions": f"{base_url}/chat/completions",
            "search": f"{base_url}/search",
            "stats": f"{base_url}/stats",
        },
        "claude_code_mcp": {
            "cli": claude_cli,
            "mcp_json": claude_mcp_json,
        },
        "cline": cline_config,
        "continue": continue_config,
        "aider": {
            "cli": aider_cmd,
        },
    }


def format_client_configs(configs: dict[str, Any]) -> str:
    """Format clean, ready-to-paste client snippets for terminal output."""
    ep = configs["endpoints"]
    lines = [
        "Endpoints:",
        f"  Health : {ep['health']}",
        f"  Models : {ep['models']}",
        f"  Chat   : {ep['chat_completions']}",
        f"  Search : {ep['search']}",
        f"  Stats  : {ep['stats']}",
        "",
        "Client Snippets (copy/paste):",
        "",
        "  [1] Claude Code (MCP):",
        f"      {configs['claude_code_mcp']['cli']}",
        "      # Or add to .mcp.json:",
        *[f"      {ln}" for ln in json.dumps(configs["claude_code_mcp"]["mcp_json"], indent=2).splitlines()],
        "",
        "  [2] Cline / Continue (OpenAI-compatible gateway):",
        f"      Base URL : {configs['base_url']}",
        f"      API Key  : kvhawk-local",
        f"      Model    : {configs['cline']['openAiModelId']}",
        "      # Continue config.json snippet:",
        *[f"      {ln}" for ln in json.dumps(configs["continue"], indent=2).splitlines()],
        "",
        "  [3] Aider:",
        f"      {configs['aider']['cli']}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Persistent Verified `.kvimage` Mount + Incremental `.kvlayer` Sync
# ---------------------------------------------------------------------------
def _repo_image_ref(repo_path: Path) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", repo_path.name.strip().lower()).strip("-") or "repo"
    short_hash = hashlib.sha256(str(repo_path.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"{slug}-{short_hash}:latest"


def _scan_repo_hashes(repo_path: Path, *, secret_firewall: bool = True) -> dict[str, str]:
    """Return `{rel_posix: sha256}` for all non-ignored, non-binary tracked files."""
    fw = IgnoreFirewall(repo_path, block_secrets=secret_firewall)
    out: dict[str, str] = {}
    for fp, rel in _iter_repo_files(repo_path, firewall=fw):
        if rel.startswith(".kvhawk/") or rel == ".kvhawk" or rel.startswith(".git/"):
            continue
        if fp.suffix.lower() in BINARY_EXTS:
            continue
        try:
            raw = fp.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue
        out[rel] = hashlib.sha256(raw).hexdigest()
    return out


def _read_text_safe(fp: Path) -> str | None:
    try:
        raw = fp.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw[:4096]:
        return None
    return raw.decode("utf-8", errors="replace")


@dataclass
class MountResult:
    workspace: KVHawkWorkspace
    repo_path: Path
    store_dir: Path
    image_ref: str
    remounted: bool
    mint_or_mount_ms: float
    incremental_layer_ms: float
    incremental_files: int
    n_files: int
    n_blocks: int
    n_symbols: int
    file_hashes: dict[str, str] = field(default_factory=dict)
    auto_healed: bool = False
    quarantined_path: str | None = None
    migration_action: str = "mint"
    migration_reason: str = ""


def _quarantine_corrupt_image(img_dir: Path, root_store: Path, reason: str) -> Path:
    """Move a corrupt `.kvimage` directory into `.kvhawk/quarantine-<ts>/` and emit a 1-line warning."""
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    q_dir = root_store / f"quarantine-{ts}-{uuid.uuid4().hex[:6]}"
    q_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(img_dir), str(q_dir))
    sys.stderr.write(
        f"[kvhawk up] WARNING: corrupt .kvimage quarantined to {q_dir} ({reason}); cleanly re-minting.\n"
    )
    sys.stderr.flush()
    return q_dir


def mint_or_mount_repo(
    repo_path: str | Path,
    *,
    store_dir: str | Path | None = None,
    mode: str = "lexical",
    dense_model: str | None = None,
    ast_chunking: bool = True,
    max_blocks: int = 50000,
    secret_policy: str = "block",
    expected_format_version: str = KVIMAGE_FORMAT_VERSION,
    model_weight_sha: str | None = None,
    fcd_verdict: str | None = None,
) -> MountResult:
    """Mint `<repo>` into a verified `.kvimage` on first run, or fast-remount + `.kvlayer` sync."""
    repo_p = Path(repo_path).resolve()
    if not repo_p.exists() or not repo_p.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {repo_p}")

    root_store = Path(store_dir).resolve() if store_dir is not None else (repo_p / ".kvhawk")
    images_dir = root_store / "images"
    layers_dir = root_store / "layers"
    images_dir.mkdir(parents=True, exist_ok=True)
    layers_dir.mkdir(parents=True, exist_ok=True)
    state_path = root_store / UP_STATE_FILENAME

    image_ref = _repo_image_ref(repo_p)
    store = KVImageStore(images_dir)

    t0 = time.perf_counter()
    remounted = False
    base_hashes: dict[str, str] = {}
    auto_healed = False
    quarantined_path: str | None = None
    migration_action = "mint"
    migration_reason = "initial mint"

    can_remount = False
    cand_dir = store.image_dir_for(image_ref)
    if cand_dir.exists():
        try:
            ver = store.verify_image(image_ref)
            if not bool(ver.get("verified") or ver.get("ok")):
                raise ValueError(f"verify_image returned unverified: {ver}")
            compat = check_image_compatibility(
                cand_dir,
                expected_format_version=expected_format_version,
                expected_model_weight_sha=model_weight_sha,
                fcd_verdict=fcd_verdict,
            )
            migration_action = str(compat["action"])
            migration_reason = str(compat["reason"])
            if migration_action in ("remint_format_mismatch", "remint_fcd_blocked"):
                sys.stderr.write(
                    f"[kvhawk up] WARNING: .kvimage incompatible ({migration_action}: {migration_reason}); "
                    f"auto-migrating via clean re-mint.\n"
                )
                sys.stderr.flush()
                can_remount = False
            else:
                can_remount = True
        except Exception as exc:
            q_dir = _quarantine_corrupt_image(cand_dir, root_store, str(exc))
            auto_healed = True
            quarantined_path = str(q_dir)
            migration_action = "auto_heal_quarantine"
            migration_reason = str(exc)
            can_remount = False

    if can_remount and state_path.is_file():
        try:
            saved_state = json.loads(state_path.read_text(encoding="utf-8"))
            if (
                saved_state.get("image_ref") == image_ref
                and saved_state.get("mode") == mode
                and isinstance(saved_state.get("base_hashes"), dict)
            ):
                base_hashes = {str(k): str(v) for k, v in saved_state["base_hashes"].items()}
                remounted = True
        except Exception:
            remounted = False

    if not remounted:
        base_hashes = _scan_repo_hashes(repo_p, secret_firewall=True)
        store.build_image(
            repo_p,
            image_ref,
            mode=mode,
            dense_model=dense_model,
            ast_chunking=ast_chunking,
            secret_firewall=True,
            secret_policy=secret_policy,
            max_blocks=max_blocks,
            format_version=expected_format_version,
            model_weight_sha=model_weight_sha,
        )
        ver = store.verify_image(image_ref)
        if not (ver.get("verified") or ver.get("ok")):
            raise RuntimeError(f"Newly minted .kvimage failed SHA-256 verification: {ver}")
        _atomic_write_bytes(
            state_path,
            json.dumps(
                {
                    "schema": "kvhawk.up_state/v1",
                    "repo_path": str(repo_p),
                    "image_ref": image_ref,
                    "mode": mode,
                    "format_version": expected_format_version,
                    "model_weight_sha": model_weight_sha,
                    "base_hashes": base_hashes,
                    "updated_at": time.time(),
                },
                indent=2,
            ).encode("utf-8"),
        )

    ws = KVHawkWorkspace(
        repo_path=None,
        mode=mode,
        dense_model=dense_model,
        persist=False,
        watch=False,
        git_layers=False,
        ast_chunking=ast_chunking,
    )
    ws.mount_image("root", image_ref, namespace="default", verify=True, store_dir=images_dir)
    mint_or_mount_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Incremental diff against base_hashes -> commit a single clean .kvlayer if files changed on disk
    current_hashes = _scan_repo_hashes(repo_p, secret_firewall=True) if remounted else dict(base_hashes)
    changed_files: dict[str, str] = {}
    deleted_files: list[str] = []
    if remounted:
        for rel, h in current_hashes.items():
            if base_hashes.get(rel) != h:
                txt = _read_text_safe(repo_p / rel)
                if txt is not None:
                    changed_files[rel] = txt
        for rel in base_hashes:
            if rel not in current_hashes:
                deleted_files.append(rel)

    inc_ms = 0.0
    if changed_files or deleted_files:
        ti0 = time.perf_counter()
        layer_name = f"remount_sync_{int(time.time() * 1000)}"
        ws.commit_layer(
            name=layer_name,
            files=changed_files if changed_files else None,
            whiteout_paths=deleted_files if deleted_files else None,
            layer_dir=layers_dir / layer_name,
        )
        inc_ms = round((time.perf_counter() - ti0) * 1000.0, 2)

    st = ws.stats()
    return MountResult(
        workspace=ws,
        repo_path=repo_p,
        store_dir=root_store,
        image_ref=image_ref,
        remounted=remounted,
        mint_or_mount_ms=mint_or_mount_ms,
        incremental_layer_ms=inc_ms,
        incremental_files=len(changed_files) + len(deleted_files),
        n_files=int(st.get("n_files") or len(current_hashes)),
        n_blocks=int(st.get("active_blocks", 0)),
        n_symbols=int(st.get("n_symbols", 0)),
        file_hashes=current_hashes,
        auto_healed=auto_healed,
        quarantined_path=quarantined_path,
        migration_action=migration_action,
        migration_reason=migration_reason,
    )


# ---------------------------------------------------------------------------
# 4. Live `.kvlayer` File Watcher (Watchdog + Polling Safety Net)
# ---------------------------------------------------------------------------
class KVLayerLiveWatcher:
    """Watches `<repo>` for saved edits and commits debounced, coalesced `.kvlayer` errata patches."""

    def __init__(
        self,
        workspace: KVHawkWorkspace,
        repo_root: Path,
        layers_dir: Path,
        *,
        initial_hashes: dict[str, str] | None = None,
        poll_interval_ms: int = 150,
        debounce_ms: int = 300,
        on_commit: Callable[[list[dict[str, Any]]], None] | None = None,
    ) -> None:
        self.workspace = workspace
        self.repo_root = Path(repo_root).resolve()
        self.layers_dir = Path(layers_dir).resolve()
        self.layers_dir.mkdir(parents=True, exist_ok=True)
        self.poll_interval_s = max(0.05, float(poll_interval_ms) / 1000.0)
        self.debounce_s = max(0.0, float(debounce_ms) / 1000.0)
        self._on_commit = on_commit

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._wakeup = threading.Event()
        self._worker: threading.Thread | None = None
        self._observer: Any = None
        self._hashes: dict[str, str] = (
            dict(initial_hashes) if initial_hashes is not None else _scan_repo_hashes(self.repo_root)
        )
        self._seq = 0
        self._last_event_ts = 0.0
        self._pending_dirty = False

        self.active = False
        self.backend = "poll"
        self.layers_committed = 0
        self.files_committed = 0
        self.git_lock_deferrals = 0
        self.last_layer_name: str | None = None
        self.last_patched_path: str | None = None
        self.last_patch_ms = 0.0
        self.errors = 0
        self.last_error: str | None = None

    def _trigger(self) -> None:
        self._last_event_ts = time.monotonic()
        self._pending_dirty = True
        self._wakeup.set()

    def _git_locked(self) -> bool:
        return (self.repo_root / ".git").exists() and git_lock_active(self.repo_root)

    def start(self) -> None:
        if self.active:
            return
        self._stop_evt.clear()
        self._wakeup.clear()

        # Optional watchdog observer accelerates wakeups on inotify-capable filesystems.
        try:
            from watchdog.events import FileSystemEvent, FileSystemEventHandler
            from watchdog.observers import Observer

            watcher_ref = self

            class _WakeHandler(FileSystemEventHandler):
                def on_any_event(self, event: FileSystemEvent) -> None:
                    if event.is_directory:
                        return
                    raw = event.src_path.decode("utf-8", errors="replace") if isinstance(event.src_path, bytes) else str(event.src_path)
                    if ".kvhawk" in raw.split(os.sep) or ".git" in raw.split(os.sep):
                        return
                    watcher_ref._trigger()

            obs = Observer()
            obs.schedule(_WakeHandler(), str(self.repo_root), recursive=True)
            obs.start()
            self._observer = obs
            self.backend = "watchdog+poll"
        except Exception:
            self._observer = None
            self.backend = "poll"

        self._worker = threading.Thread(target=self._loop, name="kvhawk-up-watcher", daemon=True)
        self._worker.start()
        self.active = True

    def stop(self) -> None:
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
            self._worker.join(timeout=2.0)
            self._worker = None
        self.active = False

    def sync_now(self) -> list[dict[str, Any]]:
        """Scan `<repo>` once and coalesce all modified/deleted files into ONE clean `.kvlayer` commit."""
        if self._git_locked():
            self.git_lock_deferrals += 1
            return []

        committed: list[dict[str, Any]] = []
        with self._lock:
            current = _scan_repo_hashes(self.repo_root, secret_firewall=True)
            changed_rels = sorted(rel for rel, h in current.items() if self._hashes.get(rel) != h)
            deleted_rels = sorted(rel for rel in self._hashes if rel not in current)
            if not changed_rels and not deleted_rels:
                return []

            changed_files: dict[str, str] = {}
            for rel in changed_rels:
                txt = _read_text_safe(self.repo_root / rel)
                if txt is not None:
                    changed_files[rel] = txt

            if not changed_files and not deleted_rels:
                return []

            self._seq += 1
            if len(changed_files) + len(deleted_rels) == 1:
                only_rel = next(iter(changed_files.keys())) if changed_files else deleted_rels[0]
                safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(only_rel).stem)[:32] or "file"
                prefix = "del_" if (not changed_files and deleted_rels) else ""
                layer_name = f"live_{self._seq:06d}_{prefix}{safe_stem}"
            else:
                layer_name = f"live_{self._seq:06d}_batch_{len(changed_files) + len(deleted_rels)}"

            t0 = time.perf_counter()
            try:
                res = self.workspace.commit_layer(
                    name=layer_name,
                    files=changed_files if changed_files else None,
                    whiteout_paths=deleted_rels if deleted_rels else None,
                    layer_dir=self.layers_dir / layer_name,
                )
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                for rel in changed_files:
                    self._hashes[rel] = current[rel]
                    committed.append({"layer": layer_name, "path": rel, "action": "upsert", "ms": dt_ms, "result": res})
                for rel in deleted_rels:
                    self._hashes.pop(rel, None)
                    committed.append({"layer": layer_name, "path": rel, "action": "delete", "ms": dt_ms, "result": res})
                self.layers_committed += 1
                self.files_committed += len(committed)
                self.last_layer_name = layer_name
                self.last_patched_path = committed[-1]["path"]
                self.last_patch_ms = dt_ms
            except Exception as exc:
                self.errors += 1
                self.last_error = f"{layer_name}: {exc}"

        if committed and self._on_commit is not None:
            try:
                self._on_commit(committed)
            except Exception as exc:
                self.errors += 1
                self.last_error = f"on_commit: {exc}"

        return committed

    def _has_diff(self) -> tuple[bool, dict[str, str]]:
        current = _scan_repo_hashes(self.repo_root, secret_firewall=True)
        with self._lock:
            changed = current != self._hashes
        return changed, current

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            self._wakeup.wait(timeout=self.poll_interval_s)
            woke = self._wakeup.is_set()
            self._wakeup.clear()
            if self._stop_evt.is_set():
                break
            try:
                if self._git_locked():
                    self.git_lock_deferrals += 1
                    continue

                dirty, prev_snap = self._has_diff()
                if not dirty and not self._pending_dirty and not woke:
                    continue

                if self.debounce_s > 0.0:
                    last_change = max(self._last_event_ts, time.monotonic())
                    while not self._stop_evt.is_set():
                        if self._git_locked():
                            self.git_lock_deferrals += 1
                            last_change = time.monotonic()
                            self._stop_evt.wait(timeout=min(0.05, self.poll_interval_s))
                            continue
                        rem = self.debounce_s - (time.monotonic() - last_change)
                        if rem > 0.0:
                            if self._wakeup.wait(timeout=min(rem, 0.05)):
                                self._wakeup.clear()
                                last_change = max(self._last_event_ts, time.monotonic())
                            continue
                        # Quiet window elapsed — verify no further hash churn or git lock before committing
                        if self._git_locked():
                            self.git_lock_deferrals += 1
                            last_change = time.monotonic()
                            continue
                        still_dirty, cur_snap = self._has_diff()
                        if cur_snap != prev_snap:
                            prev_snap = cur_snap
                            last_change = time.monotonic()
                            continue
                        if not still_dirty:
                            self._pending_dirty = False
                        break

                if self._stop_evt.is_set():
                    break
                self._pending_dirty = False
                self.sync_now()
            except Exception as exc:
                self.errors += 1
                self.last_error = str(exc)

    def stats(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "backend": self.backend,
            "poll_interval_ms": round(self.poll_interval_s * 1000.0, 1),
            "debounce_ms": round(self.debounce_s * 1000.0, 1),
            "layers_committed": self.layers_committed,
            "files_committed": self.files_committed,
            "git_lock_deferrals": self.git_lock_deferrals,
            "last_layer_name": self.last_layer_name,
            "last_patched_path": self.last_patched_path,
            "last_patch_ms": self.last_patch_ms,
            "errors": self.errors,
            "last_error": self.last_error,
        }


# ---------------------------------------------------------------------------
# 4B. Hybrid Pass-Through Proxy (`--upstream`) + Live Token/USD Savings Counter
# ---------------------------------------------------------------------------
_COMPLEX_SYNTHESIS_CUES = (
    "refactor",
    "redesign",
    "architect",
    "implement",
    "rewrite",
    "write a ",
    "explain how",
    "compare",
    "optimize",
    "review",
    "fix the bug",
    "add feature",
    "migrate",
    "design ",
    "generate ",
    "summarize the architecture",
)

_DIRECT_LOOKUP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("symbol_def", re.compile(r"\b(?:where\s+is|which\s+file\s+defines|find\s+symbol|definition\s+of|locate\s+symbol|locate)\s+[`'\"]?([A-Za-z_][A-Za-z0-9_]*)[`'\"]?", re.I)),
    ("callers", re.compile(r"\b(?:who\s+calls|callers\s+of|what\s+calls|references\s+to)\s+[`'\"]?([A-Za-z_][A-Za-z0-9_]*)[`'\"]?", re.I)),
    ("file_read", re.compile(r"\b(?:show\s+file|read\s+file|read|open\s+file|symbols\s+in)\s+[`'\"]?([A-Za-z0-9_./-]+\.[A-Za-z0-9_]+)[`'\"]?", re.I)),
)

_FENCED_DUMP_RE = re.compile(r"```[A-Za-z0-9_+-]*\n.*?```", re.S)
_XML_FILE_DUMP_RE = re.compile(r"<file\b[^>]*>.*?</file>", re.S | re.I)
_FILE_HEADER_SECTION_RE = re.compile(
    r"(?:^|\n)(?:#\s*FILE:|---\s*FILE:|===\s*FILE:|File:)\s*[^\n]+\n(?:(?!\n(?:Question:|User:|Task:|Prompt:|Please\b|Explain\b|Refactor\b|Implement\b|Review\b|Fix\b|How\b|Why\b|What\b|Where\b|Who\b)).)*",
    re.S,
)


def _proxy_approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(len(text.split()), (len(text) + 3) // 4)


def _proxy_extract_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if "text" in item:
                    parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content)


def _normalize_upstream_chat_url(upstream_url: str) -> str:
    url = str(upstream_url).strip().rstrip("/")
    if not url:
        raise ValueError("upstream_url must be a non-empty URL")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def _strip_redundant_repo_dumps(text: str) -> tuple[str, int]:
    """Strip bloated pasted raw repo file dumps from a message while keeping instructions/questions."""
    if not text or len(text) < 240:
        return text, 0

    stripped_chars = 0
    cleaned = text

    def _replace_fenced(m: re.Match[str]) -> str:
        nonlocal stripped_chars
        blk = m.group(0)
        if len(blk) >= 200:
            stripped_chars += len(blk)
            return "[... redundant raw file excerpt omitted; replaced by verified .kvimage context ...]"
        return blk

    cleaned = _FENCED_DUMP_RE.sub(_replace_fenced, cleaned)

    def _replace_xml(m: re.Match[str]) -> str:
        nonlocal stripped_chars
        blk = m.group(0)
        if len(blk) >= 160:
            stripped_chars += len(blk)
            return "[... redundant raw file dump omitted; replaced by verified .kvimage context ...]"
        return blk

    cleaned = _XML_FILE_DUMP_RE.sub(_replace_xml, cleaned)

    def _replace_hdr(m: re.Match[str]) -> str:
        nonlocal stripped_chars
        blk = m.group(0)
        if len(blk) >= 200:
            stripped_chars += len(blk)
            return "\n[... redundant raw file dump omitted; replaced by verified .kvimage context ...]"
        return blk

    cleaned = _FILE_HEADER_SECTION_RE.sub(_replace_hdr, cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, stripped_chars


def _has_tool_protocol(payload: Mapping[str, Any], raw_messages: Sequence[Any]) -> bool:
    """Return True if the OpenAI request uses tool/function calling or contains tool outputs."""
    if payload.get("tools") or payload.get("tool_choice") is not None:
        return True
    if payload.get("functions") or payload.get("function_call") is not None:
        return True
    for m in raw_messages:
        if not isinstance(m, Mapping):
            continue
        role = str(m.get("role", "")).lower()
        if role in ("tool", "function"):
            return True
        if m.get("tool_calls") or m.get("tool_call_id") or m.get("function_call"):
            return True
    return False


class HybridUpstreamProxy:
    """Hybrid OpenAI pass-through proxy with local `.kvimage` interception and live token/$ savings."""

    _RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        *,
        upstream_url: str,
        upstream_model: str | None = None,
        api_key_env: str = DEFAULT_UPSTREAM_API_KEY_ENV,
        price_per_1m_in: float = DEFAULT_UPSTREAM_PRICE_IN,
        price_per_1m_out: float = DEFAULT_UPSTREAM_PRICE_OUT,
        local_first: bool = False,
        gpu_backend: Any | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        retry_backoff_s: float = 0.2,
        print_summary: bool = True,
    ) -> None:
        self.upstream_url = str(upstream_url).strip()
        self.chat_endpoint = _normalize_upstream_chat_url(self.upstream_url)
        self.upstream_model = upstream_model
        self.api_key_env = str(api_key_env or DEFAULT_UPSTREAM_API_KEY_ENV)
        self.price_per_1m_in = max(0.0, float(price_per_1m_in))
        self.price_per_1m_out = max(0.0, float(price_per_1m_out))
        self.local_first = bool(local_first)
        self.gpu_backend = gpu_backend
        self.timeout_s = max(0.5, float(timeout_s))
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_s = max(0.01, float(retry_backoff_s))
        self.print_summary = bool(print_summary)

        self._lock = threading.Lock()
        self._baseline_prompt_tokens = 0
        self._forwarded_prompt_tokens = 0
        self._tokens_saved = 0
        self._usd_saved = 0.0
        self._local_handled = 0
        self._upstream_forwarded = 0
        self._secrets_redacted = 0
        self._upstream_retries = 0

    def _try_local_lookup(
        self,
        query: str,
        workspace: Any,
    ) -> tuple[str | None, str]:
        """Attempt high-confidence local resolution for direct symbol/file/caller lookups."""
        q_clean = query.strip()
        q_low = q_clean.lower()
        has_complex_cue = any(cue in q_low for cue in _COMPLEX_SYNTHESIS_CUES)

        if workspace is not None and not has_complex_cue:
            for kind, pat in _DIRECT_LOOKUP_PATTERNS:
                m = pat.search(q_clean)
                if not m:
                    continue
                target = m.group(1)
                if kind == "symbol_def" and hasattr(workspace, "find_symbol"):
                    res = workspace.find_symbol(target, top_k=5)
                    matches = res.get("matches") or res.get("symbols") or res.get("hits") or []
                    if matches:
                        lines = [f"[KVHawk Local .kvimage Lookup] Symbol `{target}`:"]
                        for item in matches[:4]:
                            rel = item.get("rel_path") or item.get("file") or "?"
                            ls = item.get("line_start") or item.get("line") or 1
                            le = item.get("line_end") or ls
                            sig = str(item.get("signature") or item.get("text") or "").strip().splitlines()[0][:140]
                            lines.append(f"- {rel}:{ls}-{le} `{sig}`")
                        return "\n".join(lines), "local_symbol_lookup"
                elif kind == "callers" and hasattr(workspace, "graph_neighbors"):
                    g = workspace.graph_neighbors(symbol=target, direction="in", depth=1, max_nodes=12)
                    nodes = g.get("nodes") or g.get("neighbors") or g.get("callers") or []
                    edges = g.get("edges") or []
                    if nodes or edges:
                        lines = [f"[KVHawk Local .kvimage Graph] Callers of `{target}`:"]
                        for n in nodes[:6]:
                            rel = n.get("rel_path") or n.get("file") or "?"
                            sym = n.get("symbol") or n.get("name") or "?"
                            ls = n.get("line_start") or n.get("line") or 1
                            lines.append(f"- {sym} ({rel}:{ls})")
                        if not nodes and edges:
                            for e in edges[:6]:
                                lines.append(f"- {e}")
                        return "\n".join(lines), "local_caller_lookup"
                elif kind == "file_read" and hasattr(workspace, "read_file_span"):
                    try:
                        rd = workspace.read_file_span(target, line_start=1, line_end=120)
                        txt = str(rd.get("text") or rd.get("content") or "").strip()
                        if txt:
                            return f"[KVHawk Local .kvimage Read] `{target}`:\n{txt[:1600]}", "local_file_lookup"
                    except Exception:
                        pass

            # Fallback high-confidence search for short direct lookup queries or --local-first
            if self.local_first and hasattr(workspace, "search"):
                res = workspace.search(q_clean, top_k=3, expand_graph=True)
                hits = res.get("hits") or res.get("results") or []
                if hits:
                    lines = ["[KVHawk Local-First .kvimage Answer]"]
                    for h in hits[:3]:
                        rel = h.get("rel_path", "?")
                        ls = h.get("line_start", 1)
                        snippet = str(h.get("text", "")).strip()[:220]
                        lines.append(f"- {rel}:{ls}: {snippet}")
                    return "\n".join(lines), "local_first_search"

        return None, "forward_upstream"

    def _build_distilled_context(self, query: str, workspace: Any, *, max_chars: int = 1600) -> str:
        if workspace is None or not hasattr(workspace, "search"):
            return ""
        res = workspace.search(query, top_k=4, expand_graph=True)
        hits = res.get("hits") or res.get("results") or []
        if not hits:
            return ""
        lines = ["[KVHAWK VERIFIED .KVIMAGE CONTEXT]"]
        used = len(lines[0])
        for h in hits[:4]:
            rel = h.get("rel_path", "?")
            ls = h.get("line_start", 1)
            le = h.get("line_end", ls)
            txt = str(h.get("text", "")).strip()
            snippet = txt[: max(120, min(420, max_chars - used))]
            block = f"# FILE: {rel} (lines {ls}-{le})\n{snippet}"
            if used + len(block) > max_chars and len(lines) > 1:
                break
            lines.append(block)
            used += len(block)
        return "\n\n".join(lines)

    def _record_and_print(
        self,
        *,
        route: str,
        baseline_prompt_tokens: int,
        forwarded_prompt_tokens: int,
        tokens_saved: int,
        usd_saved: float,
    ) -> dict[str, Any]:
        with self._lock:
            self._baseline_prompt_tokens += int(baseline_prompt_tokens)
            self._forwarded_prompt_tokens += int(forwarded_prompt_tokens)
            self._tokens_saved += int(tokens_saved)
            self._usd_saved += float(usd_saved)
            if route == "local":
                self._local_handled += 1
            else:
                self._upstream_forwarded += 1
            snap = {
                "baseline_prompt_tokens": self._baseline_prompt_tokens,
                "forwarded_prompt_tokens": self._forwarded_prompt_tokens,
                "tokens_saved": self._tokens_saved,
                "usd_saved": round(self._usd_saved, 6),
                "local_handled": self._local_handled,
                "upstream_forwarded": self._upstream_forwarded,
            }
        if self.print_summary:
            print(
                f"[kvhawk proxy] route={route} | "
                f"tokens_saved={snap['tokens_saved']:,} | "
                f"usd_saved=${snap['usd_saved']:.6f} | "
                f"local_handled={snap['local_handled']} | "
                f"upstream_forwarded={snap['upstream_forwarded']}",
                flush=True,
            )
        return snap

    def _build_local_response(
        self,
        payload: dict[str, Any],
        *,
        local_answer: str,
        local_reason: str,
        baseline_prompt_tokens: int,
    ) -> dict[str, Any]:
        comp_tokens = max(1, _proxy_approx_tokens(local_answer))
        turn_tokens_saved = baseline_prompt_tokens
        turn_usd_saved = (
            (baseline_prompt_tokens / 1_000_000.0) * self.price_per_1m_in
            + (comp_tokens / 1_000_000.0) * self.price_per_1m_out
        )
        cum = self._record_and_print(
            route="local",
            baseline_prompt_tokens=baseline_prompt_tokens,
            forwarded_prompt_tokens=0,
            tokens_saved=turn_tokens_saved,
            usd_saved=turn_usd_saved,
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": str(payload.get("model") or "kvhawk-local-system1"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": local_answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": comp_tokens,
                "total_tokens": comp_tokens,
            },
            "x_kvhawk": {
                "route": "local",
                "reason": local_reason,
                "upstream_forwarded": False,
                "baseline_prompt_tokens": baseline_prompt_tokens,
                "forwarded_prompt_tokens": 0,
                "tokens_saved": turn_tokens_saved,
                "usd_saved": round(turn_usd_saved, 6),
                "cumulative": cum,
            },
        }

    def _prepare_upstream_payload(
        self,
        payload: dict[str, Any],
        raw_messages: Sequence[Any],
        *,
        latest_user: str,
        workspace: Any,
        tool_passthrough: bool,
    ) -> tuple[dict[str, Any], int, int, int, str]:
        """Prepare outbound OpenAI payload, preserving tools untouched and scrubbing all secrets."""
        fwd_payload = dict(payload)
        total_stripped_chars = 0

        if tool_passthrough:
            # Preserve tools, tool_choice, tool_calls, and role=='tool' messages completely untouched
            # except for outbound secret redaction.
            preserved_msgs: list[dict[str, Any]] = []
            for m in raw_messages:
                if isinstance(m, Mapping):
                    preserved_msgs.append(dict(m))
            redacted_msgs, n_redacted = redact_secrets_in_obj(preserved_msgs)
            fwd_payload["messages"] = redacted_msgs
            forwarded_prompt_tokens = sum(
                _proxy_approx_tokens(_proxy_extract_text(m.get("content")))
                for m in redacted_msgs
                if isinstance(m, Mapping)
            )
            reason = "tool_passthrough"
        else:
            cleaned_messages: list[dict[str, Any]] = []
            for m in raw_messages:
                if not isinstance(m, Mapping):
                    continue
                role = str(m.get("role", "user")).lower()
                txt = _proxy_extract_text(m.get("content"))
                cleaned_txt, s_chars = _strip_redundant_repo_dumps(txt)
                total_stripped_chars += s_chars
                new_m = dict(m)
                new_m["role"] = role
                new_m["content"] = cleaned_txt
                cleaned_messages.append(new_m)

            core_query = ""
            for m in reversed(cleaned_messages):
                if m["role"] == "user" and str(m.get("content", "")).strip():
                    core_query = str(m["content"]).strip()
                    break
            if not core_query:
                core_query = latest_user

            distilled = self._build_distilled_context(core_query, workspace)
            if distilled:
                if cleaned_messages and cleaned_messages[0]["role"] == "system":
                    cleaned_messages[0]["content"] = f"{cleaned_messages[0]['content']}\n\n{distilled}".strip()
                else:
                    cleaned_messages.insert(0, {"role": "system", "content": distilled})

            redacted_msgs, n_redacted = redact_secrets_in_obj(cleaned_messages)
            fwd_payload["messages"] = redacted_msgs
            forwarded_prompt_tokens = sum(
                _proxy_approx_tokens(_proxy_extract_text(m.get("content")))
                for m in redacted_msgs
                if isinstance(m, Mapping)
            )
            reason = "distilled_proxy_forward"

        if n_redacted > 0:
            with self._lock:
                self._secrets_redacted += int(n_redacted)

        if self.upstream_model:
            fwd_payload["model"] = self.upstream_model
        elif not fwd_payload.get("model"):
            fwd_payload["model"] = "gpt-4o-mini"

        return fwd_payload, total_stripped_chars, forwarded_prompt_tokens, int(n_redacted), reason

    def _build_upstream_request(self, fwd_payload: dict[str, Any]) -> urllib.request.Request:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.api_key_env)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return urllib.request.Request(
            url=self.chat_endpoint,
            data=json.dumps(fwd_payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

    def _open_upstream_with_retry(self, fwd_payload: dict[str, Any]):
        """Execute outbound HTTP POST to `--upstream` with bounded retry/backoff on 429/5xx."""
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = self._build_upstream_request(fwd_payload)
            try:
                return urllib.request.urlopen(req, timeout=self.timeout_s)
            except urllib.error.HTTPError as exc:
                code = int(exc.code)
                detail = exc.read().decode("utf-8", errors="replace")[:512]
                retry_after_hdr = exc.headers.get("Retry-After") if exc.headers else None
                exc.close()
                if code in self._RETRYABLE_STATUS and attempt < self.max_retries:
                    delay = self.retry_backoff_s * (2 ** attempt)
                    if retry_after_hdr is not None:
                        try:
                            delay = min(2.0, max(0.01, float(retry_after_hdr)))
                        except ValueError:
                            pass
                    with self._lock:
                        self._upstream_retries += 1
                    time.sleep(delay)
                    last_err = RuntimeError(f"Upstream HTTP {code} from {self.chat_endpoint}: {detail}")
                    continue
                raise RuntimeError(f"Upstream HTTP {code} from {self.chat_endpoint}: {detail}") from exc
            except urllib.error.URLError as exc:
                if attempt < self.max_retries:
                    with self._lock:
                        self._upstream_retries += 1
                    time.sleep(self.retry_backoff_s * (2 ** attempt))
                    last_err = RuntimeError(f"Upstream connection error for {self.chat_endpoint}: {exc.reason}")
                    continue
                raise RuntimeError(f"Upstream connection error for {self.chat_endpoint}: {exc.reason}") from exc
        assert last_err is not None
        raise last_err

    def handle_chat_completions(
        self,
        payload: dict[str, Any],
        *,
        workspace: Any = None,
    ) -> dict[str, Any]:
        raw_messages = payload.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("OpenAI payload requires a non-empty 'messages' list")

        # Count exact baseline prompt tokens across all incoming messages
        msg_texts = [_proxy_extract_text(m.get("content")) for m in raw_messages if isinstance(m, Mapping)]
        baseline_prompt_tokens = sum(_proxy_approx_tokens(t) for t in msg_texts)

        # Extract latest user message as core query
        latest_user = ""
        for m in reversed(raw_messages):
            if isinstance(m, Mapping) and str(m.get("role", "")).lower() == "user":
                latest_user = _proxy_extract_text(m.get("content")).strip()
                if latest_user:
                    break
        if not latest_user:
            latest_user = msg_texts[-1].strip() if msg_texts else ""

        tool_passthrough = _has_tool_protocol(payload, raw_messages)

        # 1. Try high-confidence local lookup (0 upstream tokens!) — NEVER hijack tool-calling turns
        if not tool_passthrough:
            local_answer, local_reason = self._try_local_lookup(latest_user, workspace)
            if local_answer is not None:
                return self._build_local_response(
                    payload,
                    local_answer=local_answer,
                    local_reason=local_reason,
                    baseline_prompt_tokens=baseline_prompt_tokens,
                )

        # 2. Prepare outbound payload (tool pass-through or distilled .kvimage context + secret redaction)
        fwd_payload, total_stripped_chars, forwarded_prompt_tokens, n_redacted, reason = (
            self._prepare_upstream_payload(
                payload,
                raw_messages,
                latest_user=latest_user,
                workspace=workspace,
                tool_passthrough=tool_passthrough,
            )
        )
        fwd_payload.pop("stream", None)

        with self._open_upstream_with_retry(fwd_payload) as resp:
            raw_resp = json.loads(resp.read().decode("utf-8"))

        turn_tokens_saved = max(0, baseline_prompt_tokens - forwarded_prompt_tokens)
        turn_usd_saved = (turn_tokens_saved / 1_000_000.0) * self.price_per_1m_in
        cum = self._record_and_print(
            route="upstream",
            baseline_prompt_tokens=baseline_prompt_tokens,
            forwarded_prompt_tokens=forwarded_prompt_tokens,
            tokens_saved=turn_tokens_saved,
            usd_saved=turn_usd_saved,
        )

        out = dict(raw_resp) if isinstance(raw_resp, Mapping) else {"raw": raw_resp}
        out["x_kvhawk"] = {
            "route": "upstream",
            "reason": reason,
            "upstream_forwarded": True,
            "upstream_endpoint": self.chat_endpoint,
            "tool_passthrough": tool_passthrough,
            "secrets_redacted": n_redacted,
            "stripped_chars": total_stripped_chars,
            "baseline_prompt_tokens": baseline_prompt_tokens,
            "forwarded_prompt_tokens": forwarded_prompt_tokens,
            "tokens_saved": turn_tokens_saved,
            "usd_saved": round(turn_usd_saved, 6),
            "cumulative": cum,
        }
        return out

    def handle_chat_completions_stream(
        self,
        payload: dict[str, Any],
        *,
        workspace: Any = None,
    ):
        """Yield OpenAI-compatible SSE `bytes` frames ending in `data: [DONE]\\n\\n`."""
        raw_messages = payload.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("OpenAI payload requires a non-empty 'messages' list")

        msg_texts = [_proxy_extract_text(m.get("content")) for m in raw_messages if isinstance(m, Mapping)]
        baseline_prompt_tokens = sum(_proxy_approx_tokens(t) for t in msg_texts)

        latest_user = ""
        for m in reversed(raw_messages):
            if isinstance(m, Mapping) and str(m.get("role", "")).lower() == "user":
                latest_user = _proxy_extract_text(m.get("content")).strip()
                if latest_user:
                    break
        if not latest_user:
            latest_user = msg_texts[-1].strip() if msg_texts else ""

        tool_passthrough = _has_tool_protocol(payload, raw_messages)

        if not tool_passthrough:
            local_answer, local_reason = self._try_local_lookup(latest_user, workspace)
            if local_answer is not None:
                local_resp = self._build_local_response(
                    payload,
                    local_answer=local_answer,
                    local_reason=local_reason,
                    baseline_prompt_tokens=baseline_prompt_tokens,
                )
                yield from _completion_to_sse_chunks(local_resp)
                return

        fwd_payload, _stripped, forwarded_prompt_tokens, _n_redacted, _reason = (
            self._prepare_upstream_payload(
                payload,
                raw_messages,
                latest_user=latest_user,
                workspace=workspace,
                tool_passthrough=tool_passthrough,
            )
        )
        fwd_payload["stream"] = True

        resp = self._open_upstream_with_retry(fwd_payload)
        turn_tokens_saved = max(0, baseline_prompt_tokens - forwarded_prompt_tokens)
        turn_usd_saved = (turn_tokens_saved / 1_000_000.0) * self.price_per_1m_in
        self._record_and_print(
            route="upstream",
            baseline_prompt_tokens=baseline_prompt_tokens,
            forwarded_prompt_tokens=forwarded_prompt_tokens,
            tokens_saved=turn_tokens_saved,
            usd_saved=turn_usd_saved,
        )

        try:
            ctype = str(resp.headers.get("Content-Type", "")).lower()
            if "text/event-stream" in ctype:
                saw_done = False
                for raw_line in resp:
                    if b"[DONE]" in raw_line:
                        saw_done = True
                    yield raw_line
                if not saw_done:
                    yield b"\ndata: [DONE]\n\n"
            else:
                raw_resp = json.loads(resp.read().decode("utf-8"))
                out = dict(raw_resp) if isinstance(raw_resp, Mapping) else {"raw": raw_resp}
                yield from _completion_to_sse_chunks(out)
        finally:
            resp.close()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": True,
                "upstream_url": self.upstream_url,
                "chat_endpoint": self.chat_endpoint,
                "upstream_model": self.upstream_model,
                "api_key_env": self.api_key_env,
                "price_per_1m_in": self.price_per_1m_in,
                "price_per_1m_out": self.price_per_1m_out,
                "local_first": self.local_first,
                "timeout_s": self.timeout_s,
                "max_retries": self.max_retries,
                "baseline_prompt_tokens": self._baseline_prompt_tokens,
                "forwarded_prompt_tokens": self._forwarded_prompt_tokens,
                "tokens_saved": self._tokens_saved,
                "usd_saved": round(self._usd_saved, 6),
                "local_handled": self._local_handled,
                "upstream_forwarded": self._upstream_forwarded,
                "secrets_redacted": self._secrets_redacted,
                "upstream_retries": self._upstream_retries,
            }


# ---------------------------------------------------------------------------
# 5. Live Gateway Runtime (`KVHawkUpRuntime`) + Self-Check
# ---------------------------------------------------------------------------
def _http_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 5.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


class KVHawkUpRuntime:
    """Manages a mounted `.kvimage` workspace, `.kvlayer` live watcher, optional GPU 3-bit backend, and HTTP gateway/proxy."""

    def __init__(
        self,
        repo_path: str | Path = ".",
        *,
        host: str = DEFAULT_UP_HOST,
        port: int = DEFAULT_UP_PORT,
        store_dir: str | Path | None = None,
        mode: str = "lexical",
        dense_model: str | None = None,
        gateway_mode: str = "managed_hybrid",
        upstream_url: str | None = None,
        upstream_model: str | None = None,
        upstream_api_key_env: str = DEFAULT_UPSTREAM_API_KEY_ENV,
        upstream_price_per_1m_in: float = DEFAULT_UPSTREAM_PRICE_IN,
        upstream_price_per_1m_out: float = DEFAULT_UPSTREAM_PRICE_OUT,
        upstream_timeout_s: float = 30.0,
        local_first: bool = False,
        gpu: bool = False,
        gpu_model: str | None = None,
        gpu_dry_run: bool = False,
        gpu_compaction_interval: int = 5,
        watch: bool = True,
        poll_interval_ms: int = 150,
        debounce_ms: int = 300,
        max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS,
        expected_format_version: str = KVIMAGE_FORMAT_VERSION,
        model_weight_sha: str | None = None,
        fcd_verdict: str | None = None,
        ast_chunking: bool = True,
        max_blocks: int = 50000,
    ) -> None:
        self.repo_path = Path(repo_path).resolve()
        self.host = host
        self.port = int(port)
        self.store_dir = Path(store_dir).resolve() if store_dir is not None else (self.repo_path / ".kvhawk")
        self.mode = mode
        self.dense_model = dense_model
        self.gateway_mode = gateway_mode
        self.upstream_url = upstream_url
        self.upstream_model = upstream_model
        self.upstream_api_key_env = str(upstream_api_key_env or DEFAULT_UPSTREAM_API_KEY_ENV)
        self.upstream_price_per_1m_in = float(upstream_price_per_1m_in)
        self.upstream_price_per_1m_out = float(upstream_price_per_1m_out)
        self.upstream_timeout_s = max(0.5, float(upstream_timeout_s))
        self.local_first = bool(local_first)
        self.gpu_enabled = bool(gpu)
        self.gpu_model = gpu_model or DEFAULT_GPU_MODEL_ID
        self.gpu_dry_run = bool(gpu_dry_run)
        self.gpu_compaction_interval = max(1, int(gpu_compaction_interval))
        self.watch_enabled = bool(watch)
        self.poll_interval_ms = int(poll_interval_ms)
        self.debounce_ms = max(0, int(debounce_ms))
        self.max_concurrent_requests = max(0, int(max_concurrent_requests))
        self.expected_format_version = str(expected_format_version)
        self.model_weight_sha = model_weight_sha
        self.fcd_verdict = fcd_verdict
        self.ast_chunking = bool(ast_chunking)
        self.max_blocks = int(max_blocks)

        self.env: dict[str, Any] = detect_environment()
        self.mount: MountResult | None = None
        self.gateway: UnifiedAIGateway | None = None
        self.gpu_server: Live3BitRepoServer | None = None
        self.proxy: HybridUpstreamProxy | None = None
        self.watcher: KVLayerLiveWatcher | None = None
        self.server: Any = None
        self._server_thread: threading.Thread | None = None
        self._stop_lock = threading.Lock()
        self._stopped = False

    @property
    def bound_port(self) -> int:
        if self.server is not None:
            return int(self.server.server_address[1])
        return self.port

    def start(self) -> dict[str, Any]:
        self._stopped = False
        self.mount = mint_or_mount_repo(
            self.repo_path,
            store_dir=self.store_dir,
            mode=self.mode,
            dense_model=self.dense_model,
            ast_chunking=self.ast_chunking,
            max_blocks=self.max_blocks,
            expected_format_version=self.expected_format_version,
            model_weight_sha=self.model_weight_sha,
            fcd_verdict=self.fcd_verdict,
        )

        gw_cfg = GatewayConfig(
            mode=self.gateway_mode,  # type: ignore[arg-type]
            managed_endpoint=self.upstream_url if self.gateway_mode == "managed_hybrid" else None,
            self_hosted_endpoint=self.upstream_url if self.gateway_mode == "self_hosted" else None,
            managed_model=self.upstream_model or "kvhawk-managed-hybrid",
            self_hosted_model=self.upstream_model or "kvhawk-self-hosted",
        )
        self.gateway = UnifiedAIGateway(config=gw_cfg, workspace=self.mount.workspace)

        if self.gpu_enabled:
            self.gpu_server = Live3BitRepoServer(
                self.repo_path,
                store_dir=self.store_dir,
                model_id=self.gpu_model,
                use_cuda_graph=True,
                dry_run=self.gpu_dry_run,
                compaction_interval=self.gpu_compaction_interval,
            )
            self.gpu_server.mint_initial()

        if self.upstream_url:
            self.proxy = HybridUpstreamProxy(
                upstream_url=self.upstream_url,
                upstream_model=self.upstream_model,
                api_key_env=self.upstream_api_key_env,
                price_per_1m_in=self.upstream_price_per_1m_in,
                price_per_1m_out=self.upstream_price_per_1m_out,
                local_first=self.local_first,
                gpu_backend=self.gpu_server,
                timeout_s=self.upstream_timeout_s,
            )

        on_watcher_commit: Callable[[list[dict[str, Any]]], None] | None = None
        if self.gpu_server is not None:
            gpu_ref = self.gpu_server

            def _on_commit(committed: list[dict[str, Any]]) -> None:
                paths = [str(c["path"]) for c in committed if c.get("path")]
                if paths:
                    gpu_ref.incremental_remint_files(paths)

            on_watcher_commit = _on_commit

        if self.watch_enabled:
            self.watcher = KVLayerLiveWatcher(
                self.mount.workspace,
                self.repo_path,
                self.store_dir / "layers",
                initial_hashes=self.mount.file_hashes,
                poll_interval_ms=self.poll_interval_ms,
                debounce_ms=self.debounce_ms,
                on_commit=on_watcher_commit,
            )
            self.watcher.start()

        self.server = create_server(
            workspace=self.mount.workspace,
            host=self.host,
            port=self.port,
            gateway=self.gateway,
            gpu_backend=self.gpu_server,
            proxy_backend=self.proxy,
            max_concurrent_requests=self.max_concurrent_requests,
        )
        self.server.kvhawk_watcher = self.watcher  # type: ignore[attr-defined]
        self.kv_bridge = getattr(self.server, "kvhawk_kv_bridge", None)
        self.kv_emitter = getattr(self.server, "kvhawk_kv_emitter", None)
        self._server_thread = threading.Thread(target=self.server.serve_forever, name="kvhawk-up-http", daemon=True)
        self._server_thread.start()

        configs = build_client_configs(
            repo_path=self.repo_path,
            host=self.host,
            port=self.bound_port,
            model_id=(
                self.upstream_model
                if self.proxy is not None and self.upstream_model
                else (self.gpu_model if self.gpu_server is not None else "kvhawk-managed-hybrid")
            ),
        )
        return {
            "ok": True,
            "repo_path": str(self.repo_path),
            "store_dir": str(self.store_dir),
            "image_ref": self.mount.image_ref,
            "remounted": self.mount.remounted,
            "auto_healed": self.mount.auto_healed,
            "quarantined_path": self.mount.quarantined_path,
            "migration_action": self.mount.migration_action,
            "migration_reason": self.mount.migration_reason,
            "mint_or_mount_ms": self.mount.mint_or_mount_ms,
            "incremental_layer_ms": self.mount.incremental_layer_ms,
            "incremental_files": self.mount.incremental_files,
            "n_files": self.mount.n_files,
            "n_blocks": self.mount.n_blocks,
            "n_symbols": self.mount.n_symbols,
            "env": self.env,
            "gpu": self.gpu_server.stats() if self.gpu_server is not None else None,
            "proxy": self.proxy.stats() if self.proxy is not None else None,
            "watcher": self.watcher.stats() if self.watcher is not None else {"active": False},
            "kv_emitter": self.kv_bridge.stats() if self.kv_bridge is not None else None,
            "configs": configs,
        }

    def self_check(self) -> dict[str, Any]:
        """Verify live HTTP endpoints (`/health`, `/v1/models`, `/v1/search`, `/v1/stats`)."""
        base = f"http://{self.host}:{self.bound_port}"
        st_h, body_h = _http_json(f"{base}/health")
        st_m, body_m = _http_json(f"{base}/v1/models")
        st_s, body_s = _http_json(f"{base}/v1/search", {"query": "def ", "top_k": 3})
        st_st, body_st = _http_json(f"{base}/v1/stats")
        ok = (
            st_h == 200 and bool(body_h.get("ok"))
            and st_m == 200 and body_m.get("object") == "list" and len(body_m.get("data", [])) >= 1
            and st_s == 200 and isinstance(body_s.get("hits", body_s.get("results", [])), list)
            and st_st == 200 and bool(body_st.get("ok"))
        )
        return {
            "ok": ok,
            "health_status": st_h,
            "models_count": len(body_m.get("data", [])),
            "search_status": st_s,
            "stats_status": st_st,
        }

    def stop(self) -> None:
        with self._stop_lock:
            if self._stopped:
                return
            self._stopped = True
        if self.watcher is not None:
            try:
                self.watcher.sync_now()
            except Exception:
                pass
            self.watcher.stop()
        if self.server is not None:
            try:
                self.server.shutdown()
                self.server.server_close()
            except Exception:
                pass
            self.server = None
        if self._server_thread is not None:
            self._server_thread.join(timeout=2.0)
            self._server_thread = None
        if self.gpu_server is not None:
            try:
                self.gpu_server.close()
            except Exception:
                pass
            self.gpu_server = None
        if self.mount is not None:
            try:
                if self.proxy is not None:
                    stats_snap = {
                        "updated_at": time.time(),
                        "proxy": self.proxy.stats(),
                        "watcher": self.watcher.stats() if self.watcher is not None else None,
                    }
                    _atomic_write_bytes(
                        self.store_dir / "last_shutdown_stats.json",
                        json.dumps(stats_snap, indent=2).encode("utf-8"),
                    )
            except Exception:
                pass
            try:
                self.mount.workspace.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 6. CLI Wiring (`kvhawk up`)
# ---------------------------------------------------------------------------
def add_up_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("repo_path", nargs="?", default=".", help="Repository directory to mount (default: '.')")
    p.add_argument("--host", default=DEFAULT_UP_HOST, help=f"Gateway bind host (default: {DEFAULT_UP_HOST})")
    p.add_argument("--port", type=int, default=DEFAULT_UP_PORT, help=f"Gateway bind port (default: {DEFAULT_UP_PORT}; 0 = ephemeral)")
    p.add_argument("--store", default=None, help="Persistent .kvimage/.kvlayer store directory (default: <repo>/.kvhawk)")
    p.add_argument("--mode", default="lexical", choices=["lexical", "hybrid_cpu"], help="Indexing mode (default: lexical, zero downloads)")
    p.add_argument("--dense-model", default=None, help="Optional ONNX dense model for --mode hybrid_cpu")
    p.add_argument(
        "--gateway-mode",
        default="managed_hybrid",
        choices=["local_only", "self_hosted", "managed_hybrid"],
        help="UnifiedAIGateway routing mode (default: managed_hybrid)",
    )
    p.add_argument("--gpu", action="store_true", help="Attach live 4K 3-bit Pre-RoPE CUDAGraph GPU backend (Live3BitRepoServer)")
    p.add_argument("--gpu-model", default=DEFAULT_GPU_MODEL_ID, help=f"Model ID for --gpu (default: {DEFAULT_GPU_MODEL_ID})")
    p.add_argument("--gpu-dry-run", action="store_true", help="Run --gpu backend in CPU-only dry-run mode (no GPU/torch)")
    p.add_argument(
        "--upstream",
        "--upstream-url",
        dest="upstream_url",
        default=None,
        help="OpenAI-compatible upstream base URL for hybrid pass-through proxy (e.g. https://api.openai.com/v1)",
    )
    p.add_argument("--upstream-model", default=None, help="Optional upstream model ID override")
    p.add_argument(
        "--upstream-api-key-env",
        default=DEFAULT_UPSTREAM_API_KEY_ENV,
        help=f"Env var holding upstream Bearer API key (default: {DEFAULT_UPSTREAM_API_KEY_ENV})",
    )
    p.add_argument(
        "--upstream-price-per-1m-in",
        type=float,
        default=DEFAULT_UPSTREAM_PRICE_IN,
        help=f"Upstream input price per 1M tokens in USD for savings counter (default: {DEFAULT_UPSTREAM_PRICE_IN:.2f})",
    )
    p.add_argument(
        "--upstream-price-per-1m-out",
        type=float,
        default=DEFAULT_UPSTREAM_PRICE_OUT,
        help=f"Upstream output price per 1M tokens in USD for savings counter (default: {DEFAULT_UPSTREAM_PRICE_OUT:.2f})",
    )
    p.add_argument(
        "--upstream-timeout",
        type=float,
        default=30.0,
        help="Upstream HTTP request timeout in seconds (default: 30.0)",
    )
    p.add_argument("--local-first", action="store_true", help="Prefer answering grounded repo queries locally before forwarding to --upstream")
    p.add_argument("--no-watch", action="store_true", help="Disable live .kvlayer file watcher")
    p.add_argument("--poll-interval-ms", type=int, default=150, help="Watcher poll safety-net interval in ms (default: 150)")
    p.add_argument("--debounce-ms", type=int, default=300, help="Watcher burst debounce window in ms (default: 300)")
    p.add_argument(
        "--max-concurrent-requests",
        type=int,
        default=DEFAULT_MAX_CONCURRENT_REQUESTS,
        help=f"Bounded concurrent HTTP requests before returning 503 (default: {DEFAULT_MAX_CONCURRENT_REQUESTS})",
    )
    p.add_argument("--no-ast", action="store_true", help="Disable Tree-sitter AST chunking")
    p.add_argument("--max-blocks", type=int, default=50000, help="Maximum chunks to index (default: 50000)")
    p.add_argument("--print-configs", action="store_true", help="Print Claude Code / Cline / Continue / Aider configs and exit")
    p.add_argument("--auto", action="store_true", help="Auto-detect installed coding agents, wire MCP configs safely, warm index, and start gateway")
    p.add_argument("--dry-run", action="store_true", help="With --auto: preview detected agents and MCP config updates without writing or starting server")
    p.add_argument("--mcp-root", action="append", default=None, help="Root directory for MCP config wiring with --auto (repeatable)")
    p.add_argument("--git-hooks", action="store_true", help="Install non-destructive post-commit/post-checkout git hooks for silent background reindexing")
    p.add_argument("--remove-git-hooks", action="store_true", help="Remove KVHawk-managed git hooks cleanly")
    p.add_argument("--once", action="store_true", help="Mount, run live HTTP self-check, print endpoints/configs, and exit 0")
    p.add_argument("--json", action="store_true", help="Emit JSON output (useful with --once or --print-configs)")


def run_up(args: argparse.Namespace) -> int:
    repo_p = Path(args.repo_path).resolve()
    if args.print_configs:
        configs = build_client_configs(repo_path=repo_p, host=args.host, port=int(args.port))
        if args.json:
            print(json.dumps(configs, indent=2))
        else:
            print(format_client_configs(configs))
        return 0

    rt = KVHawkUpRuntime(
        repo_path=repo_p,
        host=args.host,
        port=int(args.port),
        store_dir=args.store,
        mode=args.mode,
        dense_model=args.dense_model,
        gateway_mode=args.gateway_mode,
        upstream_url=args.upstream_url,
        upstream_model=args.upstream_model,
        upstream_api_key_env=args.upstream_api_key_env,
        upstream_price_per_1m_in=float(args.upstream_price_per_1m_in),
        upstream_price_per_1m_out=float(args.upstream_price_per_1m_out),
        upstream_timeout_s=float(getattr(args, "upstream_timeout", 30.0)),
        local_first=bool(args.local_first),
        gpu=bool(args.gpu),
        gpu_model=args.gpu_model,
        gpu_dry_run=bool(args.gpu_dry_run),
        watch=not bool(args.no_watch),
        poll_interval_ms=int(args.poll_interval_ms),
        debounce_ms=int(getattr(args, "debounce_ms", 300)),
        max_concurrent_requests=int(getattr(args, "max_concurrent_requests", DEFAULT_MAX_CONCURRENT_REQUESTS)),
        ast_chunking=not bool(args.no_ast),
        max_blocks=int(args.max_blocks),
    )

    try:
        info = rt.start()
        if args.once:
            check = rt.self_check()
            info["self_check"] = check
            if args.json:
                print(json.dumps(info, indent=2))
            else:
                _print_banner(info)
                print(f"\nSelf-check: {'PASS' if check['ok'] else 'FAIL'} "
                      f"(health={check['health_status']}, models={check['models_count']}, "
                      f"search={check['search_status']}, stats={check['stats_status']})")
                print("")
                print(format_client_configs(info["configs"]))
            return 0 if check["ok"] else 1

        _print_banner(info)
        print("")
        print(format_client_configs(info["configs"]))
        print("\nKVHawk gateway running. Press Ctrl-C to stop.", flush=True)

        stop_evt = threading.Event()

        def _sig(_signum: int, _frame: Any) -> None:
            stop_evt.set()

        try:
            signal.signal(signal.SIGINT, _sig)
            signal.signal(signal.SIGTERM, _sig)
        except Exception:
            pass

        while not stop_evt.is_set():
            stop_evt.wait(timeout=0.5)
        return 0
    finally:
        rt.stop()


def _print_banner(info: dict[str, Any]) -> None:
    env = info["env"]
    gpu_str = (
        f"CUDA ({', '.join(g['name'] for g in env['gpus'])})"
        if env.get("cuda_available")
        else f"CPU-only ({env['cpu_count']} cores, Zero-PyTorch)"
    )
    action = "Remounted verified .kvimage" if info["remounted"] else "Minted + verified .kvimage"
    print(f"KVHawk up :: {info['repo_path']}")
    print(f"  Runtime : {gpu_str}")
    print(f"  Store   : {info['store_dir']} ({info['image_ref']})")
    print(f"  Mount   : {action} in {info['mint_or_mount_ms']:.1f} ms "
          f"({info['n_files']} files, {info['n_blocks']} blocks, {info['n_symbols']} symbols)")
    if info["incremental_files"] > 0:
        print(f"  Sync    : Committed .kvlayer for {info['incremental_files']} changed file(s) in {info['incremental_layer_ms']:.1f} ms")
    if info.get("gpu"):
        g = info["gpu"]
        g_mode = "dry-run" if g.get("dry_run") else g.get("cuda_graph_mode", "cuda")
        print(
            f"  GPU     : Live3BitRepoServer ({g.get('model_id')}, 4K/{g.get('k_codec_mode')}, "
            f"mode={g_mode}, paged={g.get('n_paged_tokens', 0)} tok)"
        )
    if info.get("proxy"):
        pr = info["proxy"]
        print(
            f"  Proxy   : Hybrid -> {pr.get('chat_endpoint')} "
            f"(in=${pr.get('price_per_1m_in', 3.0):.2f}/1M, out=${pr.get('price_per_1m_out', 15.0):.2f}/1M) | "
            f"tokens_saved={pr.get('tokens_saved', 0)} usd_saved=${pr.get('usd_saved', 0.0):.6f} "
            f"local_handled={pr.get('local_handled', 0)} upstream_forwarded={pr.get('upstream_forwarded', 0)}"
        )
    w = info["watcher"]
    w_str = f"active ({w.get('backend', 'poll')}, {w.get('poll_interval_ms', 150)} ms)" if w.get("active") else "disabled"
    print(f"  Watcher : {w_str}")


def _can_encode_dash(stream: Any = None) -> bool:
    target = stream if stream is not None else sys.stdout
    enc = getattr(target, "encoding", None) or os.environ.get("PYTHONIOENCODING", "").split(":")[0].strip() or sys.getpreferredencoding(False) or "utf-8"
    try:
        "\u2014".encode(enc, errors="strict")
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def detect_and_wire_agents(
    repo_path: str | Path,
    *,
    home_dir: str | Path | None = None,
    mcp_roots: Sequence[str | Path] | None = None,
    mode: str = "lexical",
    write: bool = True,
) -> dict[str, Any]:
    """Auto-detect installed coding agents (Claude Code, OpenCode, Codex, Cursor) and wire MCP configs idempotently."""
    from .agent_kits import detect_installed_clients
    from .ops import MCP_CLIENT_RELATIVE_PATHS, init_mcp_config

    repo_p = Path(repo_path).expanduser().resolve()
    home_p = Path(home_dir).expanduser().resolve() if home_dir is not None else Path.home().resolve()
    roots = [Path(r).expanduser().resolve() for r in mcp_roots] if mcp_roots else []

    raw_detected = detect_installed_clients(home_dir=home_p)
    detected_map: dict[str, dict[str, Any]] = {
        str(item["id"]): dict(item)
        for item in raw_detected
        if item.get("supports_mcp") and item.get("id") in MCP_CLIENT_RELATIVE_PATHS
    }

    # Check additional explicit mcp_roots or project markers for client presence
    extra_markers: dict[str, tuple[str, ...]] = {
        "claude": (".claude", ".mcp.json"),
        "opencode": (".config/opencode", ".config/opencode/opencode.json"),
        "codex": (".codex", ".codex/config.toml"),
        "cursor": (".cursor", ".cursor/mcp.json"),
    }
    search_bases = [home_p, repo_p, *roots]
    for cid, markers in extra_markers.items():
        if cid in detected_map and not detected_map[cid].get("detected"):
            for base in search_bases:
                for m in markers:
                    cand = base / m
                    if cand.exists():
                        detected_map[cid]["detected"] = True
                        detected_map[cid]["path"] = str(cand)
                        break
                if detected_map[cid]["detected"]:
                    break

    priority = ("claude", "opencode", "codex", "cursor", "antigravity", "windsurf", "hermes")
    detected_ids = [cid for cid in priority if cid in detected_map and detected_map[cid].get("detected")]

    wired_configs: dict[str, Any] = {}
    if detected_ids:
        if roots:
            for r in roots:
                res = init_mcp_config(
                    r,
                    clients=detected_ids,
                    project_dir=repo_p,
                    mode=mode,
                    write=bool(write),
                    resolve_python=True,
                    profile="daily",
                )
                for k, v in (res.get("configs") or {}).items():
                    wired_configs[f"{r}:{k}" if len(roots) > 1 else k] = v
        else:
            if "claude" in detected_ids:
                c_res = init_mcp_config(
                    repo_p,
                    clients=("claude",),
                    project_dir=repo_p,
                    mode=mode,
                    write=bool(write),
                    resolve_python=True,
                    profile="daily",
                )
                wired_configs.update(c_res.get("configs") or {})
            home_clients = [cid for cid in detected_ids if cid != "claude"]
            if home_clients:
                h_res = init_mcp_config(
                    home_p,
                    clients=home_clients,
                    project_dir=repo_p,
                    mode=mode,
                    write=bool(write),
                    resolve_python=True,
                    profile="daily",
                )
                wired_configs.update(h_res.get("configs") or {})

    return {
        "detected": detected_ids,
        "wired": list(wired_configs.keys()),
        "configs": wired_configs,
        "write": bool(write),
    }


def format_up_auto_banner(info: Mapping[str, Any], *, stream: Any = None) -> str:
    """Render a crisp 3-line onboarding banner for `kvhawk up --auto`."""
    repo_name = Path(str(info.get("repo_path") or ".")).name or "repo"
    n_files = int(info.get("n_files") or 0)
    n_blocks = int(info.get("n_blocks") or 0)
    wired = list(info.get("wired_clients") or [])
    wired_str = ", ".join(wired) if wired else "none"
    host = str(info.get("host") or DEFAULT_UP_HOST)
    port = int(info.get("port") or DEFAULT_UP_PORT)
    mode = str(info.get("mode") or "lexical")
    dry_tag = " [dry-run]" if info.get("dry_run") else ""
    dash = "\u2014" if _can_encode_dash(stream) else "-"
    lines = [
        f"KVHawk live{dry_tag}: {repo_name} ({n_files} files, {n_blocks} blocks) | agents: {wired_str}",
        f"Gateway: http://{host}:{port} | MCP: {len(wired)} config(s) wired | mode: {mode}",
        f"You're live {dash} run `kvhawk top` in another tab",
    ]
    return "\n".join(lines)


__all__ = [
    "DEFAULT_UP_HOST",
    "DEFAULT_UP_PORT",
    "DEFAULT_UPSTREAM_API_KEY_ENV",
    "DEFAULT_UPSTREAM_PRICE_IN",
    "DEFAULT_UPSTREAM_PRICE_OUT",
    "HybridUpstreamProxy",
    "KVHawkUpRuntime",
    "KVLayerLiveWatcher",
    "MountResult",
    "add_up_arguments",
    "build_client_configs",
    "detect_and_wire_agents",
    "detect_environment",
    "format_client_configs",
    "format_up_auto_banner",
    "mint_or_mount_repo",
    "run_up",
]
