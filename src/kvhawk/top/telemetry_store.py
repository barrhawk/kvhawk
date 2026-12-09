"""3-Tier Long-Term KV Telemetry Store: Warm SQLite (WAL) + Cold Compressed Archives (.jsonl.gz/.zst)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .benchmark import benchmark_trace
from .monitor import PRESET_PROFILES, ExpectedBehaviorProfile, evaluate_deviance
from .protocol import KVFrame, save_trace_jsonl

DEFAULT_DB_PATH = Path.home() / ".kvhawk" / "telemetry.db"
DEFAULT_ARCHIVE_ROOT = Path.home() / ".kvhawk" / "traces"

_HIGH_SIGNAL_OPS = {
    "BREAKPOINT_HIT",
    "WATCHDOG_REFLEX",
    "MINT_KVNOT",
    "KVNOT_REPULSE",
    "MPROTECT",
    "KVUP",
    "INJECT_BIAS",
    "INJECT_SLAB",
    "INJECT_TEMP",
    "INJECT_POPOUT",
    "SPEC_COMMIT",
    "KV_FORK",
    "KV_ROLLBACK",
}


def save_trace_compressed(
    frames: List[KVFrame],
    path: Optional[Path | str] = None,
    archive_root: Path | str = DEFAULT_ARCHIVE_ROOT,
) -> Path:
    """Save KVFrames as a cold compressed `.jsonl.gz` (or `.jsonl.zst` if requested & zstandard installed)."""
    if path is None:
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        ts = int(time.time())
        target = Path(archive_root) / day / f"trace_{ts}_{uuid.uuid4().hex[:6]}.jsonl.gz"
    else:
        target = Path(path)
        if not (target.name.endswith(".gz") or target.name.endswith(".zst")):
            target = Path(str(target) + ".gz")
    return save_trace_jsonl(target, frames, compact=True)


class TelemetryStore:
    """Thread-safe WAL-mode SQLite telemetry store for episodes, high-signal events, and RSI trends."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY,
                    started_ts REAL NOT NULL,
                    model TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    source TEXT NOT NULL,
                    steps INTEGER NOT NULL,
                    mean_deviance REAL NOT NULL,
                    max_deviance REAL NOT NULL,
                    peak_sonar_snr REAL NOT NULL,
                    max_leak_mib REAL NOT NULL,
                    taint_blocks INTEGER NOT NULL,
                    kvnot_repulsions INTEGER NOT NULL,
                    whisker_flips INTEGER NOT NULL,
                    mean_s1 REAL NOT NULL DEFAULT 0.0,
                    g1_mean REAL NOT NULL DEFAULT 0.0,
                    overall_gate TEXT NOT NULL,
                    trace_path TEXT,
                    checkpoint_tag TEXT
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    episode_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    step INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    deviance_score REAL NOT NULL,
                    taint_attn REAL NOT NULL,
                    self_jev_s1 REAL NOT NULL,
                    self_jev_s3 REAL NOT NULL,
                    detail_json TEXT NOT NULL,
                    FOREIGN KEY (episode_id) REFERENCES episodes(episode_id)
                );
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_events_ep ON events(episode_id);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_events_sev ON events(severity, deviance_score);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_events_kind ON events(kind);")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def episode_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM episodes").fetchone()
            return int(row["c"]) if row else 0

    def ingest_trace(
        self,
        frames: List[KVFrame],
        model: Optional[str] = None,
        mode: str = "utility",
        source: str = "DEMO",
        checkpoint_tag: str = "",
        trace_path: str = "",
        profile: Optional[ExpectedBehaviorProfile] = None,
        episode_id: Optional[str] = None,
    ) -> str:
        """Ingest a complete trace into `episodes` and index all high-signal `events`."""
        if not frames:
            raise ValueError("Cannot ingest an empty trace")

        prof = profile or PRESET_PROFILES["coding_superthread"]
        ep_id = episode_id or f"ep_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        bench = benchmark_trace(frames)
        model_name = model or frames[0].model
        started_ts = time.time()

        dev_scores: List[float] = []
        event_rows: List[tuple] = []
        seen_ops: set[tuple[int, str, str]] = set()

        for f in frames:
            dev = evaluate_deviance(f, prof)
            dev_scores.append(dev.deviance_score)
            tainted = [p.attn_pct / 100.0 for p in f.pages if p.live and "TAINTED" in p.flags]
            peak_taint = max(tainted, default=0.0)

            if dev.severity in ("ALERT", "CRITICAL"):
                event_rows.append(
                    (
                        ep_id,
                        started_ts + f.timestamp_ms / 1000.0,
                        f.step,
                        "DEVIANCE_ALERT",
                        dev.severity,
                        dev.deviance_score,
                        peak_taint,
                        f.self_jev.s1,
                        f.self_jev.s3,
                        json.dumps(dev.to_dict(), separators=(",", ":")),
                    )
                )

            for ev in f.strace:
                key = (ev.ts_us, ev.op, ev.target)
                if key in seen_ops:
                    continue
                seen_ops.add(key)
                if ev.op.upper() in _HIGH_SIGNAL_OPS:
                    sev = "CRITICAL" if ev.status == "BLOCK" else ("ALERT" if ev.status == "WARN" else "DRIFT")
                    event_rows.append(
                        (
                            ep_id,
                            started_ts + f.timestamp_ms / 1000.0,
                            f.step,
                            ev.op.upper(),
                            sev,
                            dev.deviance_score,
                            peak_taint,
                            f.self_jev.s1,
                            f.self_jev.s3,
                            json.dumps(ev.to_dict(), separators=(",", ":")),
                        )
                    )

        mean_dev = sum(dev_scores) / len(dev_scores) if dev_scores else 0.0
        max_dev = max(dev_scores) if dev_scores else 0.0

        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO episodes (
                    episode_id, started_ts, model, mode, source, steps,
                    mean_deviance, max_deviance, peak_sonar_snr, max_leak_mib,
                    taint_blocks, kvnot_repulsions, whisker_flips,
                    mean_s1, g1_mean, overall_gate, trace_path, checkpoint_tag
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ep_id,
                    started_ts,
                    model_name,
                    mode,
                    source,
                    len(frames),
                    round(mean_dev, 4),
                    round(max_dev, 4),
                    float(bench["peak_sonar_snr"]),
                    float(bench["max_leak_mib"]),
                    int(bench["taint_blocks"]),
                    int(bench["kvnot_repulsions"]),
                    int(bench["whisker_flips"]),
                    float(bench["self_jev_calibration"]["mean_s1"]),
                    float(bench["g1_duty_cycle"]["mean_active_heads_pct"]),
                    str(bench["overall_gate"]),
                    str(trace_path),
                    checkpoint_tag,
                ),
            )
            if event_rows:
                self._conn.executemany(
                    """
                    INSERT INTO events (
                        episode_id, ts, step, kind, severity, deviance_score,
                        taint_attn, self_jev_s1, self_jev_s3, detail_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    event_rows,
                )
            self._conn.commit()
        return ep_id

    def log_event(
        self,
        episode_id: str,
        step: int,
        kind: str,
        severity: str,
        deviance_score: float = 0.0,
        taint_attn: float = 0.0,
        self_jev_s1: float = 1.0,
        self_jev_s3: float = 1.0,
        detail: Optional[Dict[str, Any]] = None,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO events (
                    episode_id, ts, step, kind, severity, deviance_score,
                    taint_attn, self_jev_s1, self_jev_s3, detail_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    episode_id,
                    time.time(),
                    step,
                    kind,
                    severity,
                    round(deviance_score, 4),
                    round(taint_attn, 4),
                    round(self_jev_s1, 4),
                    round(self_jev_s3, 4),
                    json.dumps(detail or {}, separators=(",", ":")),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def query_events(
        self,
        model: Optional[str] = None,
        min_deviance: Optional[float] = None,
        min_taint_attn: Optional[float] = None,
        kind: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if model:
            clauses.append("ep.model LIKE ?")
            params.append(f"%{model}%")
        if min_deviance is not None:
            clauses.append("e.deviance_score >= ?")
            params.append(float(min_deviance))
        if min_taint_attn is not None:
            clauses.append("e.taint_attn >= ?")
            params.append(float(min_taint_attn))
        if kind:
            clauses.append("e.kind = ?")
            params.append(kind.upper())
        if severity:
            clauses.append("e.severity = ?")
            params.append(severity.upper())

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT e.id, e.episode_id, e.ts, e.step, e.kind, e.severity,
                   e.deviance_score, e.taint_attn, e.self_jev_s1, e.self_jev_s3,
                   e.detail_json, ep.model, ep.checkpoint_tag
            FROM events e
            LEFT JOIN episodes ep ON ep.episode_id = e.episode_id
            {where}
            ORDER BY e.ts DESC, e.id DESC
            LIMIT ?
        """
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "id": r["id"],
                    "episode_id": r["episode_id"],
                    "ts": round(float(r["ts"]), 3),
                    "step": r["step"],
                    "kind": r["kind"],
                    "severity": r["severity"],
                    "deviance_score": r["deviance_score"],
                    "taint_attn": r["taint_attn"],
                    "self_jev_s1": r["self_jev_s1"],
                    "self_jev_s3": r["self_jev_s3"],
                    "model": r["model"],
                    "checkpoint_tag": r["checkpoint_tag"],
                    "detail": json.loads(r["detail_json"]),
                }
            )
        return out

    def trend_summary(self, model: Optional[str] = None, limit: int = 30) -> Dict[str, Any]:
        """Return chronological checkpoint/episode time-series for RSI trend charts."""
        clauses: List[str] = []
        params: List[Any] = []
        if model:
            clauses.append("model LIKE ?")
            params.append(f"%{model}%")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT * FROM episodes
            {where}
            ORDER BY started_ts DESC
            LIMIT ?
        """
        params.append(max(1, int(limit)))
        with self._lock:
            rows = list(reversed(self._conn.execute(sql, params).fetchall()))

        episodes = [dict(r) for r in rows]
        n = len(episodes)
        pass_rate = (sum(1 for e in episodes if e["overall_gate"] == "PASS") / n) if n else 1.0
        return {
            "schema": "kv_trends/v1",
            "db_path": str(self.db_path),
            "episode_count": n,
            "pass_rate": round(pass_rate, 4),
            "series": {
                "labels": [e.get("checkpoint_tag") or e["episode_id"][-8:] for e in episodes],
                "self_jev_s1": [round(float(e["mean_s1"]), 3) for e in episodes],
                "peak_sonar_snr": [round(float(e["peak_sonar_snr"]), 1) for e in episodes],
                "mean_deviance": [round(float(e["mean_deviance"]), 4) for e in episodes],
                "g1_mean": [round(float(e["g1_mean"]), 2) for e in episodes],
                "taint_blocks": [int(e["taint_blocks"]) for e in episodes],
            },
            "episodes": episodes,
        }
