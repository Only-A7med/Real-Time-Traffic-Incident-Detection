"""Alert history in SQLite, shared by the camera workers and the web routes."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from incident_detection.events.base import Event

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    start_ts REAL NOT NULL,
    end_ts REAL,
    wall_time REAL NOT NULL,
    track_ids TEXT NOT NULL,
    region TEXT NOT NULL,
    confidence REAL NOT NULL,
    clip_path TEXT,
    details TEXT NOT NULL,
    model_version TEXT
);
CREATE INDEX IF NOT EXISTS alerts_camera ON alerts (camera_id, wall_time);
CREATE INDEX IF NOT EXISTS alerts_type ON alerts (event_type, wall_time);
"""


class AlertStore:
    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # One connection used from several threads, serialised by the lock.
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(SCHEMA)

    def add(self, event: Event, wall_time: float, model_version: str) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO alerts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event.event_id,
                    event.camera_id,
                    event.event_type,
                    event.start_ts,
                    event.end_ts,
                    wall_time,
                    json.dumps(event.track_ids),
                    json.dumps([round(v, 1) for v in event.region]),
                    event.confidence,
                    event.clip_path,
                    json.dumps(event.details, default=str),
                    model_version,
                ),
            )
            self._db.commit()

    def finish(self, event: Event) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE alerts SET end_ts = ?, confidence = ?, track_ids = ? WHERE id = ?",
                (event.end_ts, event.confidence, json.dumps(event.track_ids), event.event_id),
            )
            self._db.commit()

    def upgrade(self, event: Event) -> None:
        """An alert whose incident became more serious keeps its id and clip."""
        with self._lock:
            self._db.execute(
                "UPDATE alerts SET event_type = ?, confidence = ?, track_ids = ?, details = ? "
                "WHERE id = ?",
                (
                    event.event_type,
                    event.confidence,
                    json.dumps(event.track_ids),
                    json.dumps(event.details, default=str),
                    event.event_id,
                ),
            )
            self._db.commit()

    def set_clip(self, event_id: str, clip_path: str) -> None:
        with self._lock:
            self._db.execute("UPDATE alerts SET clip_path = ? WHERE id = ?", (clip_path, event_id))
            self._db.commit()

    def get(self, event_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM alerts WHERE id = ?", (event_id,)).fetchone()
        return _row_dict(row) if row else None

    def query(
        self,
        camera_id: str | None = None,
        event_type: str | None = None,
        since: float | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses, values = [], []
        if camera_id:
            clauses.append("camera_id = ?")
            values.append(camera_id)
        if event_type:
            clauses.append("event_type = ?")
            values.append(event_type)
        if since is not None:
            clauses.append("wall_time >= ?")
            values.append(since)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM alerts {where} ORDER BY wall_time DESC LIMIT ?"  # noqa: S608
        with self._lock:
            rows = self._db.execute(sql, [*values, limit]).fetchall()
        return [_row_dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._db.close()


def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
    out = dict(row)
    for key in ("track_ids", "region", "details"):
        out[key] = json.loads(out[key])
    return out
