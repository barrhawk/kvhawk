"""Stratum: Git Co-Change Edges for co-evolving files without direct AST imports (zero deps, zero PyTorch)."""
from __future__ import annotations

import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .firewall import IgnoreFirewall
from .git_layers import _resolve_git_dirs_pure

_COCHANGE_BINARY_EXTS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".webp", ".bmp", ".tiff", ".tif",
    ".pdf", ".bin", ".o", ".a", ".so", ".dll", ".dylib", ".exe", ".whl", ".pyc",
    ".xz", ".gz", ".bz2", ".zip", ".tar", ".7z", ".rar", ".jar", ".class",
    ".ttf", ".otf", ".woff", ".woff2", ".eot", ".mp3", ".mp4", ".wav", ".avi", ".mov",
    ".pt", ".pth", ".safetensors", ".npy", ".npz", ".gguf", ".onnx", ".sqlite", ".db", ".kvb",
})


@dataclass(frozen=True)
class CoChangeNeighbor:
    """A companion repository file that historically co-changes with a query file."""

    rel_path: str
    cochange_count: int
    score: float


def _norm_rel(path_str: str) -> str:
    s = str(path_str or "").strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s.lstrip("/")


class GitCoChangeGraph:
    """Symmetric file-level git co-change graph with Jaccard/NPMI confidence scoring and TTL caching."""

    def __init__(
        self,
        adj: dict[str, tuple[CoChangeNeighbor, ...]] | None = None,
        *,
        file_commit_counts: dict[str, int] | None = None,
        n_commits: int = 0,
        n_edges: int = 0,
        built_at: float | None = None,
        ttl_s: float = 120.0,
    ) -> None:
        self._adj: dict[str, tuple[CoChangeNeighbor, ...]] = adj or {}
        self.file_commit_counts: dict[str, int] = dict(file_commit_counts or {})
        self.n_commits = int(n_commits)
        self.n_edges = int(n_edges)
        self.built_at = time.monotonic() if built_at is None else float(built_at)
        self.ttl_s = max(0.0, float(ttl_s))

    def is_expired(self, now: float | None = None) -> bool:
        if self.ttl_s <= 0.0:
            return False
        cur = time.monotonic() if now is None else float(now)
        return (cur - self.built_at) >= self.ttl_s

    def neighbors(
        self,
        rel_path: str,
        *,
        top_k: int = 5,
        min_cochanges: int = 1,
    ) -> list[CoChangeNeighbor]:
        """Return up to `top_k` co-changing companion files ordered by co-change count & confidence."""
        norm = _norm_rel(rel_path)
        if not norm or top_k <= 0:
            return []
        min_c = max(1, int(min_cochanges))
        cands = [n for n in self._adj.get(norm, ()) if n.cochange_count >= min_c]
        return cands[: int(top_k)]

    @classmethod
    def from_repo(
        cls,
        repo_root: str | Path | None,
        *,
        max_commits: int = 200,
        max_files_per_commit: int = 12,
        ttl_s: float = 120.0,
        timeout_s: float = 3.0,
    ) -> "GitCoChangeGraph":
        """Build a co-change graph from recent non-merge git commits (graceful empty no-op outside git)."""
        now = time.monotonic()
        if repo_root is None:
            return cls(built_at=now, ttl_s=ttl_s)
        try:
            root = Path(repo_root).resolve()
        except OSError:
            return cls(built_at=now, ttl_s=ttl_s)
        if not root.is_dir() or _resolve_git_dirs_pure(root) is None:
            return cls(built_at=now, ttl_s=ttl_s)

        cap_commits = max(1, int(max_commits))
        cap_files = max(2, int(max_files_per_commit))
        cmd = [
            "git",
            "--no-optional-locks",
            "-C",
            str(root),
            "-c",
            "core.quotePath=false",
            "log",
            "--relative",
            f"-n{cap_commits}",
            "--no-merges",
            "--name-only",
            "--pretty=format:__COMMIT__",
            "--",
            ".",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=max(0.2, float(timeout_s)),
            )
        except (OSError, subprocess.SubprocessError):
            return cls(built_at=now, ttl_s=ttl_s)

        if proc.returncode != 0 or not proc.stdout:
            return cls(built_at=now, ttl_s=ttl_s)

        exists_cache: dict[str, bool] = {}
        firewall = IgnoreFirewall(root)

        def _file_exists(rel: str) -> bool:
            cached = exists_cache.get(rel)
            if cached is not None:
                return cached
            base = rel.rsplit("/", 1)[-1].lower()
            if (
                base == ".env"
                or base.startswith(".env.")
                or base.endswith((".env", ".lock"))
                or ".min." in base
            ):
                exists_cache[rel] = False
                return False
            dot = base.rfind(".")
            if dot > 0 and base[dot:] in _COCHANGE_BINARY_EXTS:
                exists_cache[rel] = False
                return False
            if firewall.should_skip(rel, is_dir=False)[0]:
                exists_cache[rel] = False
                return False
            try:
                ok = (root / rel).is_file()
            except OSError:
                ok = False
            exists_cache[rel] = ok
            return ok

        file_commits: dict[str, int] = {}
        pair_counts: dict[tuple[str, str], int] = {}
        n_valid_commits = 0

        for block in proc.stdout.split("__COMMIT__"):
            raw_lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if not raw_lines:
                continue
            unique_raw = {_norm_rel(ln) for ln in raw_lines}
            unique_raw.discard("")
            if not unique_raw or len(unique_raw) > cap_files:
                continue
            existing = sorted(rel for rel in unique_raw if _file_exists(rel))
            if not existing:
                continue
            n_valid_commits += 1
            for rel in existing:
                file_commits[rel] = file_commits.get(rel, 0) + 1
            if len(existing) >= 2:
                for i, a in enumerate(existing):
                    for b in existing[i + 1 :]:
                        key = (a, b)
                        pair_counts[key] = pair_counts.get(key, 0) + 1

        if not pair_counts:
            return cls(
                file_commit_counts=file_commits,
                n_commits=n_valid_commits,
                n_edges=0,
                built_at=now,
                ttl_s=ttl_s,
            )

        adj_lists: dict[str, list[CoChangeNeighbor]] = {}
        n_tot = max(1, n_valid_commits)
        for (a, b), c_ab in pair_counts.items():
            ca = file_commits.get(a, c_ab)
            cb = file_commits.get(b, c_ab)
            union = max(1, ca + cb - c_ab)
            jaccard = float(c_ab) / float(union)
            if n_tot >= 2 and c_ab < n_tot:
                p_ab = float(c_ab) / float(n_tot)
                p_a = float(ca) / float(n_tot)
                p_b = float(cb) / float(n_tot)
                denom = max(1e-12, p_a * p_b)
                pmi = math.log(max(1e-12, p_ab / denom))
                neg_log_p = max(1e-12, -math.log(max(1e-12, p_ab)))
                npmi = max(0.0, min(1.0, pmi / neg_log_p))
            else:
                npmi = 1.0
            score = round(0.6 * jaccard + 0.4 * npmi, 4)
            adj_lists.setdefault(a, []).append(CoChangeNeighbor(rel_path=b, cochange_count=c_ab, score=score))
            adj_lists.setdefault(b, []).append(CoChangeNeighbor(rel_path=a, cochange_count=c_ab, score=score))

        adj: dict[str, tuple[CoChangeNeighbor, ...]] = {}
        for k, items in adj_lists.items():
            items.sort(key=lambda nb: (-nb.cochange_count, -nb.score, nb.rel_path))
            adj[k] = tuple(items)

        return cls(
            adj=adj,
            file_commit_counts=file_commits,
            n_commits=n_valid_commits,
            n_edges=len(pair_counts),
            built_at=now,
            ttl_s=ttl_s,
        )


__all__ = ["CoChangeNeighbor", "GitCoChangeGraph"]
