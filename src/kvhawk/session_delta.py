"""Session-aware Merkle hash delta/dedup cursor and local retrieval miss logging (zero PyTorch)."""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .ast_skeleton import estimate_tokens


@dataclass
class _CursorEntry:
    sha256: str
    content: str
    turn: int
    line_start: int
    line_end: int


class SessionDeltaCursor:
    """Per-session Merkle hash cache `(session_id, path) -> (sha256, content, turn)`."""

    def __init__(self, max_sessions: int = 256) -> None:
        self._lock = threading.Lock()
        self._max_sessions = max(1, int(max_sessions))
        self._session_turns: dict[str, int] = {}
        self._entries: dict[tuple[str, str], _CursorEntry] = {}

    def _evict_if_needed(self) -> None:
        if len(self._session_turns) <= self._max_sessions:
            return
        oldest_sid = next(iter(self._session_turns))
        self._session_turns.pop(oldest_sid, None)
        for k in [key for key in self._entries if key[0] == oldest_sid]:
            self._entries.pop(k, None)

    def clear_session(self, session_id: str) -> None:
        sid = str(session_id or "").strip()
        if not sid:
            return
        with self._lock:
            self._session_turns.pop(sid, None)
            for k in [key for key in self._entries if key[0] == sid]:
                self._entries.pop(k, None)

    def apply(
        self,
        session_id: str | None,
        spans: Sequence[dict[str, Any]],
        *,
        force_full: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Deduplicate unchanged spans and diff changed spans within `session_id`."""
        sid = str(session_id).strip() if session_id is not None and str(session_id).strip() else ""
        if not sid:
            out_plain = [dict(s) for s in spans]
            raw_t = sum(int(s.get("tokens_raw") or estimate_tokens(str(s.get("text") or ""))) for s in out_plain)
            pk_t = sum(int(s.get("tokens_packed") or estimate_tokens(str(s.get("text") or ""))) for s in out_plain)
            return out_plain, {
                "session_id": None,
                "turn": 0,
                "tokens_raw": raw_t,
                "tokens_packed": pk_t,
                "tokens_saved": max(0, raw_t - pk_t),
                "unchanged_count": 0,
                "diff_count": 0,
            }

        path_counts: dict[str, int] = {}
        for s in spans:
            rp = str(s.get("rel_path") or "").replace("\\", "/")
            path_counts[rp] = path_counts.get(rp, 0) + 1

        out_spans: list[dict[str, Any]] = []
        total_raw = 0
        total_packed = 0
        unchanged_count = 0
        diff_count = 0

        with self._lock:
            turn = self._session_turns.get(sid, 0) + 1
            self._session_turns[sid] = turn
            self._evict_if_needed()

            path_seen_idx: dict[str, int] = {}
            for s in spans:
                sp = dict(s)
                rp = str(sp.get("rel_path") or "").replace("\\", "/")
                ls = int(sp.get("line_start") or 1)
                le = int(sp.get("line_end") or ls)
                cur_text = str(sp.get("text") or "")
                cur_sha = hashlib.sha256(cur_text.encode("utf-8", errors="replace")).hexdigest()
                sha8 = cur_sha[:8]

                raw_tok = int(sp.get("tokens_raw") or estimate_tokens(cur_text))
                total_raw += raw_tok

                idx_for_path = path_seen_idx.get(rp, 0)
                path_seen_idx[rp] = idx_for_path + 1
                cache_path = rp if path_counts.get(rp, 0) == 1 else f"{rp}#{idx_for_path}:{ls}"
                ckey = (sid, cache_path)
                prev = self._entries.get(ckey)

                if not force_full and prev is not None and prev.sha256 == cur_sha:
                    stub = f"[UNCHANGED: {rp}@{sha8} — already in context (turn {prev.turn})]"
                    pk_tok = estimate_tokens(stub)
                    sp["text"] = stub
                    sp["delta_status"] = "unchanged"
                    sp["previous_turn"] = prev.turn
                    sp["sha256_8"] = sha8
                    sp["tokens_raw"] = raw_tok
                    sp["tokens_packed"] = pk_tok
                    sp["tokens_saved"] = max(0, raw_tok - pk_tok)
                    total_packed += pk_tok
                    unchanged_count += 1
                    out_spans.append(sp)
                    continue

                if not force_full and prev is not None and prev.sha256 != cur_sha:
                    old_lines = prev.content.splitlines(keepends=True)
                    new_lines = cur_text.splitlines(keepends=True)
                    diff_lines = list(
                        difflib.unified_diff(
                            old_lines,
                            new_lines,
                            fromfile=f"a/{rp} (turn {prev.turn})",
                            tofile=f"b/{rp} (turn {turn})",
                            n=2,
                        )
                    )
                    added = sum(
                        1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++")
                    )
                    removed = sum(
                        1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---")
                    )
                    header = f"[DELTA: {rp}@{sha8} (+{added} / -{removed} lines since turn {prev.turn})]\n"
                    diff_body = header + "".join(diff_lines)
                    pk_tok = estimate_tokens(diff_body)
                    if pk_tok < raw_tok:
                        sp["text"] = diff_body
                        sp["delta_status"] = "diff"
                        sp["previous_turn"] = prev.turn
                        sp["lines_added"] = added
                        sp["lines_removed"] = removed
                        sp["sha256_8"] = sha8
                        sp["tokens_raw"] = raw_tok
                        sp["tokens_packed"] = pk_tok
                        sp["tokens_saved"] = max(0, raw_tok - pk_tok)
                        total_packed += pk_tok
                        diff_count += 1
                        self._entries[ckey] = _CursorEntry(
                            sha256=cur_sha,
                            content=cur_text,
                            turn=turn,
                            line_start=ls,
                            line_end=le,
                        )
                        out_spans.append(sp)
                        continue

                # Full content (first time in session, force_full=True, or diff wasn't smaller)
                pk_tok = int(sp.get("tokens_packed") or estimate_tokens(cur_text))
                sp["delta_status"] = "full"
                sp["turn"] = turn
                sp["sha256_8"] = sha8
                sp["tokens_raw"] = raw_tok
                sp["tokens_packed"] = pk_tok
                sp["tokens_saved"] = max(0, raw_tok - pk_tok)
                total_packed += pk_tok
                self._entries[ckey] = _CursorEntry(
                    sha256=cur_sha,
                    content=cur_text,
                    turn=turn,
                    line_start=ls,
                    line_end=le,
                )
                out_spans.append(sp)

        return out_spans, {
            "session_id": sid,
            "turn": turn,
            "tokens_raw": total_raw,
            "tokens_packed": total_packed,
            "tokens_saved": max(0, total_raw - total_packed),
            "unchanged_count": unchanged_count,
            "diff_count": diff_count,
        }


# ---------------------------------------------------------------------------
# Local Retrieval Miss-Logging + Gentle Calibration
# ---------------------------------------------------------------------------
_MISS_LOG_LOCK = threading.Lock()
_CALIB_CACHE_LOCK = threading.Lock()
_CALIB_CACHE: dict[str, tuple[float, int, dict[str, Any]]] = {}


def _norm_rel(path: str) -> str:
    return str(path or "").replace("\\", "/").lstrip("./").strip()


def record_retrieval_miss(
    workspace_root: str | Path,
    query: str,
    returned_paths: Sequence[str],
    actual_path: str,
) -> Path:
    """Append a local retrieval miss telemetry event to `.kvhawk/retrieval_misses.jsonl`."""
    root = Path(workspace_root).resolve()
    kvh_dir = root / ".kvhawk"
    kvh_dir.mkdir(parents=True, exist_ok=True)
    log_path = kvh_dir / "retrieval_misses.jsonl"

    act = _norm_rel(actual_path)
    ret = [_norm_rel(p) for p in (returned_paths or ()) if _norm_rel(p)]
    act_parts = [seg for seg in act.split("/") if seg]
    act_dir = "/".join(act_parts[:-1]) if len(act_parts) > 1 else ""
    act_ext = Path(act).suffix.lower() if act else ""

    from .retrieval_rrf import classify_retrieval_domain, parse_query_fastpath_signals

    sig = parse_query_fastpath_signals(str(query or ""))
    dom = classify_retrieval_domain(str(query or ""))
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "query": str(query or "")[:240],
        "domain": dom,
        "has_exact_signal": bool(sig.get("has_exact_signal")),
        "has_stacktrace": bool(sig.get("stacktrace_refs")),
        "returned_paths": ret[:16],
        "actual_path": act,
        "actual_dir": act_dir,
        "actual_ext": act_ext,
    }
    line = json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n"
    with _MISS_LOG_LOCK:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
        with _CALIB_CACHE_LOCK:
            _CALIB_CACHE.pop(str(root), None)
    return log_path


def load_miss_calibrated_weights(workspace_root: str | Path | None) -> dict[str, Any]:
    """Load bounded local weight nudges from `.kvhawk/retrieval_misses.jsonl` (cached by mtime)."""
    empty: dict[str, Any] = {
        "total_misses": 0,
        "path_boosts": {},
        "dir_boosts": {},
        "ext_boosts": {},
        "lane_weights": {},
    }
    if workspace_root is None:
        return empty
    try:
        root = Path(workspace_root).resolve()
        log_path = root / ".kvhawk" / "retrieval_misses.jsonl"
        st = log_path.stat()
    except OSError:
        return empty

    cache_key = str(root)
    mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
    fsize = int(st.st_size)
    with _CALIB_CACHE_LOCK:
        cached = _CALIB_CACHE.get(cache_key)
        if cached is not None and cached[0] == mtime_ns and cached[1] == fsize:
            return cached[2]

    path_counts: dict[str, int] = {}
    dir_counts: dict[str, int] = {}
    ext_counts: dict[str, int] = {}
    exact_misses = 0
    docs_misses = 0
    total = 0

    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw_ln in fh:
                ln = raw_ln.strip()
                if not ln:
                    continue
                try:
                    ev = json.loads(ln)
                except Exception:
                    continue
                if not isinstance(ev, dict):
                    continue
                total += 1
                act = _norm_rel(ev.get("actual_path", ""))
                if act:
                    path_counts[act] = path_counts.get(act, 0) + 1
                    parts = act.split("/")
                    if len(parts) > 1:
                        d = "/".join(parts[:-1])
                        dir_counts[d] = dir_counts.get(d, 0) + 1
                    ext = Path(act).suffix.lower()
                    if ext:
                        ext_counts[ext] = ext_counts.get(ext, 0) + 1
                if ev.get("has_exact_signal"):
                    exact_misses += 1
                if ev.get("domain") == "docs":
                    docs_misses += 1
    except OSError:
        return empty

    if total == 0:
        return empty

    # Gentle bounded multipliers so local misses help without destabilizing ranking
    path_boosts = {p: round(min(1.25, 1.0 + 0.05 * c), 4) for p, c in path_counts.items()}
    dir_boosts = {d: round(min(1.15, 1.0 + 0.03 * c), 4) for d, c in dir_counts.items()}
    ext_boosts = {e: round(min(1.10, 1.0 + 0.02 * c), 4) for e, c in ext_counts.items()}
    lane_weights: dict[str, float] = {}
    if exact_misses > 0:
        lane_weights["exact"] = round(min(1.25, 1.0 + 0.04 * exact_misses), 4)
    if docs_misses > 0:
        lane_weights["docs"] = round(min(1.20, 1.0 + 0.04 * docs_misses), 4)

    result = {
        "total_misses": total,
        "path_boosts": path_boosts,
        "dir_boosts": dir_boosts,
        "ext_boosts": ext_boosts,
        "lane_weights": lane_weights,
    }
    with _CALIB_CACHE_LOCK:
        _CALIB_CACHE[cache_key] = (mtime_ns, fsize, result)
    return result
