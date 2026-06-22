from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json
import sqlite3
import uuid

from ai_engine.records import filter_searchable_vehicle_records, merge_vehicle_records


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PlateTrackRepository:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    result_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_kind ON tasks(kind)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tracks (
                    task_id TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    plate_text TEXT NOT NULL DEFAULT '',
                    plate_key TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0,
                    start_time REAL NOT NULL DEFAULT 0,
                    end_time REAL NOT NULL DEFAULT 0,
                    start_frame INTEGER NOT NULL DEFAULT 0,
                    end_frame INTEGER NOT NULL DEFAULT 0,
                    observation_count INTEGER NOT NULL DEFAULT 0,
                    best_snapshot_path TEXT NOT NULL DEFAULT '',
                    route_json TEXT NOT NULL DEFAULT '[]',
                    direction TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (task_id, track_id)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_plate_key ON tracks(plate_key)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_time ON tracks(start_time, end_time)")
            self._ensure_column(conn, "tracks", "source_track_ids_json", "TEXT NOT NULL DEFAULT '[]'")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    frame_index INTEGER NOT NULL,
                    timestamp REAL NOT NULL,
                    bbox_json TEXT NOT NULL DEFAULT '[]',
                    center_json TEXT NOT NULL DEFAULT '[]',
                    text TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0,
                    snapshot_path TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_observations_task_track ON observations(task_id, track_id)")

    @staticmethod
    def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
        columns = {str(row["name"]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def create_task(self, *, kind: str, source_path: str, filename: str) -> dict[str, Any]:
        task_id = uuid.uuid4().hex
        now = utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (id, kind, status, source_path, filename, result_json, created_at, updated_at)
                VALUES (?, ?, 'pending', ?, ?, '{}', ?, ?)
                """,
                (task_id, kind, source_path, filename, now, now),
            )
        return self.get_task(task_id)

    def complete_task(self, task_id: str, result: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET status = 'completed', result_json = ?, error = '', updated_at = ?
                WHERE id = ?
                """,
                (json.dumps(result, ensure_ascii=False), now, task_id),
            )
            self._replace_structured_records(conn, task_id, result)
        return self.get_task(task_id)

    def update_source_path(self, task_id: str, source_path: str) -> dict[str, Any]:
        now = utc_now()
        with self._connect() as conn:
            conn.execute(
                "UPDATE tasks SET source_path = ?, updated_at = ? WHERE id = ?",
                (source_path, now, task_id),
            )
        return self.get_task(task_id)

    def fail_task(self, task_id: str, error: str) -> dict[str, Any]:
        now = utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET status = 'failed', error = ?, updated_at = ?
                WHERE id = ?
                """,
                (error, now, task_id),
            )
        return self.get_task(task_id)

    def get_task(self, task_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            raise KeyError(f"未找到任务: {task_id}")
        return self._task_from_row(row)

    def list_tasks(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?",
                (max(1, min(limit, 500)),),
            ).fetchall()
        return [self._task_from_row(row) for row in rows]

    def delete_task(self, task_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                raise KeyError(f"未找到任务: {task_id}")
            task = self._task_from_row(row)
            conn.execute("DELETE FROM observations WHERE task_id = ?", (task_id,))
            conn.execute("DELETE FROM tracks WHERE task_id = ?", (task_id,))
            conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        return task

    def stats(self) -> dict[str, Any]:
        tasks = self.list_tasks(limit=500)
        completed = [task for task in tasks if task["status"] == "completed"]
        image_count = 0
        video_count = 0
        json_track_count = 0
        for task in completed:
            if task["kind"] == "image":
                image_count += 1
            if task["kind"] == "video":
                video_count += 1
            json_track_count += len(task.get("result", {}).get("tracks", []))
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS total FROM tracks").fetchone()
        structured_track_count = int(row["total"] if row is not None else 0)
        return {
            "task_count": len(tasks),
            "completed_count": len(completed),
            "image_task_count": image_count,
            "video_task_count": video_count,
            "track_count": structured_track_count or json_track_count,
        }

    def search_tracks(
        self,
        *,
        plate_query: str = "",
        start_time: float | None = None,
        end_time: float | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        plate_query = _plate_key(plate_query)
        matches: list[dict[str, Any]] = []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT tracks.*, tasks.kind AS task_kind, tasks.filename AS task_filename, tasks.source_path
                FROM tracks
                JOIN tasks ON tasks.id = tracks.task_id
                WHERE tasks.status = 'completed'
                ORDER BY tasks.created_at DESC, tracks.start_time ASC
                """
            ).fetchall()
            structured_task_ids = {str(row["task_id"]) for row in rows}

        for track in filter_searchable_vehicle_records(merge_vehicle_records([_track_from_row(row) for row in rows])):
            if not _track_matches(track, plate_query=plate_query, start_time=start_time, end_time=end_time):
                continue
            matches.append(track)
            if len(matches) >= limit:
                return matches

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tasks WHERE status = 'completed' ORDER BY created_at DESC"
            ).fetchall()

        for row in rows:
            task = self._task_from_row(row)
            if task["id"] in structured_task_ids:
                continue
            result = task.get("result", {})
            for track in filter_searchable_vehicle_records(
                merge_vehicle_records([dict(item) for item in result.get("tracks", [])]),
                task_kind=task["kind"],
            ):
                if not _track_matches(track, plate_query=plate_query, start_time=start_time, end_time=end_time):
                    continue
                item = dict(track)
                item.update(
                    {
                        "task_id": task["id"],
                        "task_kind": task["kind"],
                        "task_filename": task["filename"],
                        "source_path": task["source_path"],
                    }
                )
                matches.append(item)
                if len(matches) >= limit:
                    return matches
        return matches

    def list_observations(self, *, task_id: str, track_id: int | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM observations WHERE task_id = ?"
        params: list[Any] = [task_id]
        if track_id is not None:
            sql += " AND track_id = ?"
            params.append(int(track_id))
        sql += " ORDER BY frame_index ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_observation_from_row(row) for row in rows]

    @staticmethod
    def _task_from_row(row: sqlite3.Row) -> dict[str, Any]:
        payload = dict(row)
        payload["result"] = json.loads(payload.pop("result_json") or "{}")
        return payload

    def _replace_structured_records(self, conn: sqlite3.Connection, task_id: str, result: dict[str, Any]) -> None:
        conn.execute("DELETE FROM observations WHERE task_id = ?", (task_id,))
        conn.execute("DELETE FROM tracks WHERE task_id = ?", (task_id,))

        observations = [_normalize_observation(item) for item in result.get("observations", [])]
        for observation in observations:
            conn.execute(
                """
                INSERT INTO observations (
                    task_id, track_id, frame_index, timestamp, bbox_json,
                    center_json, text, confidence, snapshot_path
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    observation["track_id"],
                    observation["frame_index"],
                    observation["timestamp"],
                    json.dumps(observation["bbox"], ensure_ascii=False),
                    json.dumps(observation["center"], ensure_ascii=False),
                    observation["text"],
                    observation["confidence"],
                    observation["snapshot_path"],
                ),
            )

        observations_by_track: dict[int, list[dict[str, Any]]] = {}
        for observation in observations:
            observations_by_track.setdefault(int(observation["track_id"]), []).append(observation)

        task_kind = str(result.get("kind", "") or "")
        for track in filter_searchable_vehicle_records(
            merge_vehicle_records([dict(item) for item in result.get("tracks", [])]),
            task_kind=task_kind,
        ):
            track_id = int(track.get("track_id", 1))
            source_track_ids = _source_track_ids(track)
            track_observations = [
                observation
                for source_track_id in source_track_ids
                for observation in observations_by_track.get(source_track_id, [])
            ]
            route = _route_from_track(track, track_observations)
            conn.execute(
                """
                INSERT INTO tracks (
                    task_id, track_id, plate_text, plate_key, confidence,
                    start_time, end_time, start_frame, end_frame,
                    observation_count, best_snapshot_path, route_json, direction,
                    source_track_ids_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    track_id,
                    str(track.get("plate_text", "")),
                    _plate_key(str(track.get("plate_text", ""))),
                    float(track.get("confidence", 0.0) or 0.0),
                    float(track.get("start_time", _min_value(track_observations, "timestamp", 0.0)) or 0.0),
                    float(track.get("end_time", _max_value(track_observations, "timestamp", 0.0)) or 0.0),
                    int(track.get("start_frame", _min_value(track_observations, "frame_index", 0)) or 0),
                    int(track.get("end_frame", _max_value(track_observations, "frame_index", 0)) or 0),
                    int(track.get("observation_count", len(track_observations)) or 0),
                    str(track.get("best_snapshot_path", "")),
                    json.dumps(route, ensure_ascii=False),
                    str(track.get("direction") or _direction_from_route(route)),
                    json.dumps(source_track_ids, ensure_ascii=False),
                ),
            )


def _plate_key(value: str) -> str:
    return (value or "").replace("·", "").replace("-", "").replace(" ", "").upper()


def _normalize_observation(item: dict[str, Any]) -> dict[str, Any]:
    bbox = _number_list(item.get("bbox"), expected=4)
    center = _number_list(item.get("center"), expected=2)
    if not center and len(bbox) == 4:
        center = [round((bbox[0] + bbox[2]) / 2.0, 3), round((bbox[1] + bbox[3]) / 2.0, 3)]
    return {
        "track_id": int(item.get("track_id", 1) or 1),
        "frame_index": int(item.get("frame_index", 0) or 0),
        "timestamp": float(item.get("timestamp", 0.0) or 0.0),
        "bbox": bbox,
        "center": center,
        "text": str(item.get("text", item.get("plate_text", "")) or ""),
        "confidence": float(item.get("confidence", 0.0) or 0.0),
        "snapshot_path": str(item.get("snapshot_path", "") or ""),
    }


def _source_track_ids(track: dict[str, Any]) -> list[int]:
    values = track.get("source_track_ids")
    if isinstance(values, list) and values:
        return sorted({int(value) for value in values})
    return [int(track.get("track_id", 1) or 1)]


def _number_list(value: Any, *, expected: int) -> list[float]:
    if value is None:
        return []
    values = list(value)
    if len(values) != expected:
        return []
    return [float(item) for item in values]


def _route_from_track(track: dict[str, Any], observations: list[dict[str, Any]]) -> list[list[float]]:
    if track.get("route"):
        return [[float(point[0]), float(point[1])] for point in track["route"]]
    return [observation["center"] for observation in observations if observation.get("center")]


def _direction_from_route(route: list[list[float]]) -> str:
    if len(route) < 2:
        return ""
    dx = route[-1][0] - route[0][0]
    dy = route[-1][1] - route[0][1]
    if abs(dx) >= abs(dy):
        return "向右" if dx >= 0 else "向左"
    return "向下" if dy >= 0 else "向上"


def _min_value(items: list[dict[str, Any]], key: str, default: float | int) -> float | int:
    if not items:
        return default
    return min(item[key] for item in items)


def _max_value(items: list[dict[str, Any]], key: str, default: float | int) -> float | int:
    if not items:
        return default
    return max(item[key] for item in items)


def _track_matches(
    track: dict[str, Any],
    *,
    plate_query: str,
    start_time: float | None,
    end_time: float | None,
) -> bool:
    plate_text = _plate_key(str(track.get("plate_text", "")))
    if plate_query and plate_query not in plate_text:
        return False
    track_start = float(track.get("start_time", 0.0) or 0.0)
    track_end = float(track.get("end_time", track_start) or track_start)
    if start_time is not None and track_end < start_time:
        return False
    if end_time is not None and track_start > end_time:
        return False
    return True


def _track_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "task_id": row["task_id"],
        "task_kind": row["task_kind"],
        "task_filename": row["task_filename"],
        "source_path": row["source_path"],
        "track_id": int(row["track_id"]),
        "plate_text": row["plate_text"],
        "confidence": float(row["confidence"]),
        "start_time": float(row["start_time"]),
        "end_time": float(row["end_time"]),
        "start_frame": int(row["start_frame"]),
        "end_frame": int(row["end_frame"]),
        "observation_count": int(row["observation_count"]),
        "best_snapshot_path": row["best_snapshot_path"] or None,
        "source_track_ids": json.loads(row["source_track_ids_json"] or "[]") or [int(row["track_id"])],
        "route": json.loads(row["route_json"] or "[]"),
        "direction": row["direction"],
    }


def _observation_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "task_id": row["task_id"],
        "track_id": int(row["track_id"]),
        "frame_index": int(row["frame_index"]),
        "timestamp": float(row["timestamp"]),
        "bbox": json.loads(row["bbox_json"] or "[]"),
        "center": json.loads(row["center_json"] or "[]"),
        "text": row["text"],
        "confidence": float(row["confidence"]),
        "snapshot_path": row["snapshot_path"] or None,
    }
