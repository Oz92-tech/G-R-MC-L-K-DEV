"""SQLite storage layer for Retail Vision MVP.

Hardened for concurrent FastAPI threadpool execution:
- WAL journal mode + busy_timeout + foreign keys
- Explicit connection lifecycle (`db_session` context manager closing connections)
- Thread-safe one-time schema initialization per resolved DB path
- Dynamic `DB_PATH` resolution so tests can cleanly isolate via monkeypatch
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "retail_analytics.db"

_INIT_LOCK = threading.Lock()
_INITIALIZED_PATHS: set[Path] = set()

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS camera_runs (
    camera_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'market',
    source_video TEXT NOT NULL,
    annotated_video TEXT NOT NULL,
    heatmap_image TEXT NOT NULL,
    fps REAL NOT NULL,
    duration_sec REAL NOT NULL,
    total_frames INTEGER NOT NULL,
    unique_visitors INTEGER NOT NULL,
    peak_occupancy INTEGER NOT NULL,
    avg_dwell_sec REAL NOT NULL,
    kvkk_anonymized INTEGER NOT NULL DEFAULT 1,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    detail TEXT NOT NULL,
    timestamp_label TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_alerts_camera_id ON alerts(camera_id);

CREATE TABLE IF NOT EXISTS camera_zones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id TEXT NOT NULL,
    zone_id TEXT NOT NULL,
    camera_name TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT 'market',
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    zone_type TEXT NOT NULL DEFAULT 'market',
    color_hex TEXT NOT NULL,
    capacity_alert INTEGER NOT NULL DEFAULT 4,
    polygon_json TEXT NOT NULL,
    sort_order INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    UNIQUE(camera_id, zone_id)
);

CREATE INDEX IF NOT EXISTS idx_camera_zones_camera_id ON camera_zones(camera_id);

CREATE TABLE IF NOT EXISTS camera_door_lines (
    camera_id TEXT PRIMARY KEY,
    door_line_json TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS camera_settings (
    camera_id TEXT PRIMARY KEY,
    settings_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pos_uploads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    camera_id TEXT,
    rows_ingested INTEGER NOT NULL,
    total_revenue_try REAL NOT NULL,
    total_units INTEGER NOT NULL,
    date_start TEXT NOT NULL,
    date_end TEXT NOT NULL,
    uploaded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pos_uploads_camera_id ON pos_uploads(camera_id);

CREATE TABLE IF NOT EXISTS pos_transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    upload_id INTEGER NOT NULL REFERENCES pos_uploads(id) ON DELETE CASCADE,
    camera_id TEXT,
    order_id TEXT,
    ts TEXT NOT NULL,
    hour_bucket TEXT NOT NULL,
    product TEXT NOT NULL,
    category TEXT NOT NULL,
    zone_id TEXT,
    quantity REAL NOT NULL,
    unit_price_try REAL NOT NULL,
    total_try REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pos_tx_upload_id ON pos_transactions(upload_id);
CREATE INDEX IF NOT EXISTS idx_pos_tx_camera_id ON pos_transactions(camera_id);
CREATE INDEX IF NOT EXISTS idx_pos_tx_hour_bucket ON pos_transactions(hour_bucket);
"""


def _resolve_db_path(db_path: Path | None = None) -> Path:
    return Path(db_path) if db_path is not None else Path(DB_PATH)


def _open_connection(target: Path) -> sqlite3.Connection:
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 10000")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Initialize SQLite schema and WAL mode once per resolved DB path."""
    target = _resolve_db_path(db_path)
    resolved = target.resolve()
    if resolved in _INITIALIZED_PATHS and target.exists():
        return
    with _INIT_LOCK:
        if resolved in _INITIALIZED_PATHS and target.exists():
            return
        conn = _open_connection(target)
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA_SQL)
            conn.commit()
        finally:
            conn.close()
        _INITIALIZED_PATHS.add(resolved)


@contextmanager
def db_session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a WAL-enabled connection that always commits/rolls back and closes."""
    target = _resolve_db_path(db_path)
    init_db(target)
    conn = _open_connection(target)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def check_db_health(db_path: Path | None = None) -> str:
    with db_session(db_path) as conn:
        conn.execute("SELECT 1").fetchone()
    return "ok"


def save_camera_run(result: dict[str, Any], db_path: Path | None = None) -> None:
    """Upsert camera analytics payload and refresh alerts in a single transaction.

    Preserves 1-argument compatibility with `cv_engine/analyzer.py`.
    """
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO camera_runs (
                camera_id, name, mode, source_video, annotated_video, heatmap_image,
                fps, duration_sec, total_frames, unique_visitors, peak_occupancy,
                avg_dwell_sec, kvkk_anonymized, payload_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(camera_id) DO UPDATE SET
                name=excluded.name,
                mode=excluded.mode,
                source_video=excluded.source_video,
                annotated_video=excluded.annotated_video,
                heatmap_image=excluded.heatmap_image,
                fps=excluded.fps,
                duration_sec=excluded.duration_sec,
                total_frames=excluded.total_frames,
                unique_visitors=excluded.unique_visitors,
                peak_occupancy=excluded.peak_occupancy,
                avg_dwell_sec=excluded.avg_dwell_sec,
                kvkk_anonymized=excluded.kvkk_anonymized,
                payload_json=excluded.payload_json,
                updated_at=excluded.updated_at
            """,
            (
                result["camera_id"],
                result["name"],
                result.get("mode", "market"),
                result["source_video"],
                result["annotated_video"],
                result["heatmap_image"],
                result["video_meta"]["fps"],
                result["video_meta"]["duration_sec"],
                result["video_meta"]["processed_frames"],
                result["kpis"]["unique_visitors"],
                result["kpis"]["peak_occupancy"],
                result["kpis"]["avg_dwell_sec"],
                1 if result.get("kvkk_anonymized", True) else 0,
                json.dumps(result, ensure_ascii=False),
                result["updated_at"],
            ),
        )

        conn.execute("DELETE FROM alerts WHERE camera_id = ?", (result["camera_id"],))
        for alert in result.get("alerts", []):
            conn.execute(
                """
                INSERT INTO alerts (camera_id, severity, category, title, detail, timestamp_label, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result["camera_id"],
                    alert["severity"],
                    alert["category"],
                    alert["title"],
                    alert["detail"],
                    alert["timestamp_label"],
                    result["updated_at"],
                ),
            )


def list_camera_runs(db_path: Path | None = None) -> list[dict[str, Any]]:
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT camera_id, name, mode, unique_visitors, peak_occupancy, avg_dwell_sec, updated_at "
            "FROM camera_runs ORDER BY camera_id"
        ).fetchall()
    return [dict(r) for r in rows]


def get_camera_run(camera_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT payload_json FROM camera_runs WHERE camera_id = ?", (camera_id,)
        ).fetchone()
    if not row:
        return None
    return json.loads(row["payload_json"])


def replace_camera_zones(
    camera_id: str,
    zones: list[dict[str, Any]],
    camera_name: str = "",
    mode: str = "market",
    updated_at: str | None = None,
    db_path: Path | None = None,
) -> None:
    ts = updated_at or datetime.now(UTC).isoformat()
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM camera_zones WHERE camera_id = ?", (camera_id,))
        for idx, z in enumerate(zones):
            conn.execute(
                """
                INSERT INTO camera_zones (
                    camera_id, zone_id, camera_name, mode, name, category,
                    zone_type, color_hex, capacity_alert, polygon_json, sort_order, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    camera_id,
                    z["id"],
                    camera_name,
                    mode,
                    z["name"],
                    z["category"],
                    z.get("zone_type", "market"),
                    z["color_hex"],
                    int(z.get("capacity_alert", 4)),
                    json.dumps(z["polygon"]),
                    idx,
                    ts,
                ),
            )


def get_camera_zones_from_db(camera_id: str, db_path: Path | None = None) -> list[dict[str, Any]]:
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT zone_id, camera_name, mode, name, category, zone_type,
                   color_hex, capacity_alert, polygon_json
            FROM camera_zones
            WHERE camera_id = ?
            ORDER BY sort_order ASC, id ASC
            """,
            (camera_id,),
        ).fetchall()
    return [
        {
            "id": row["zone_id"],
            "name": row["name"],
            "category": row["category"],
            "zone_type": row["zone_type"],
            "color_hex": row["color_hex"],
            "capacity_alert": row["capacity_alert"],
            "polygon": json.loads(row["polygon_json"]),
            "camera_name": row["camera_name"],
            "mode": row["mode"],
        }
        for row in rows
    ]


def save_camera_door_line(
    camera_id: str,
    door_line: dict[str, Any] | None,
    updated_at: str | None = None,
    db_path: Path | None = None,
) -> None:
    ts = updated_at or datetime.now(UTC).isoformat()
    payload = json.dumps(door_line, ensure_ascii=False) if door_line else None
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO camera_door_lines (camera_id, door_line_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(camera_id) DO UPDATE SET
                door_line_json=excluded.door_line_json,
                updated_at=excluded.updated_at
            """,
            (camera_id, payload, ts),
        )


def get_camera_door_line_from_db(
    camera_id: str, db_path: Path | None = None
) -> dict[str, Any] | None:
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT door_line_json FROM camera_door_lines WHERE camera_id = ?",
            (camera_id,),
        ).fetchone()
    if not row or not row["door_line_json"]:
        return None
    return json.loads(row["door_line_json"])


def save_camera_settings(
    camera_id: str,
    settings: dict[str, Any],
    updated_at: str | None = None,
    db_path: Path | None = None,
) -> None:
    ts = updated_at or datetime.now(UTC).isoformat()
    payload = json.dumps(settings, ensure_ascii=False)
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO camera_settings (camera_id, settings_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(camera_id) DO UPDATE SET
                settings_json=excluded.settings_json,
                updated_at=excluded.updated_at
            """,
            (camera_id, payload, ts),
        )


def get_camera_settings_from_db(
    camera_id: str, db_path: Path | None = None
) -> dict[str, Any] | None:
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT settings_json FROM camera_settings WHERE camera_id = ?",
            (camera_id,),
        ).fetchone()
    if not row or not row["settings_json"]:
        return None
    return json.loads(row["settings_json"])


def insert_pos_upload_and_transactions(
    upload_meta: dict[str, Any],
    transactions: list[dict[str, Any]],
    db_path: Path | None = None,
) -> int:
    """Atomically insert a POS upload header and all its transaction rows."""
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO pos_uploads (
                filename, camera_id, rows_ingested, total_revenue_try,
                total_units, date_start, date_end, uploaded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                upload_meta["filename"],
                upload_meta.get("camera_id"),
                int(upload_meta["rows_ingested"]),
                float(upload_meta["total_revenue_try"]),
                int(upload_meta["total_units"]),
                upload_meta["date_start"],
                upload_meta["date_end"],
                upload_meta["uploaded_at"],
            ),
        )
        upload_id = int(cursor.lastrowid)
        conn.executemany(
            """
            INSERT INTO pos_transactions (
                upload_id, camera_id, order_id, ts, hour_bucket,
                product, category, zone_id, quantity, unit_price_try, total_try
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    upload_id,
                    tx.get("camera_id"),
                    tx.get("order_id"),
                    tx["ts"],
                    tx["hour_bucket"],
                    tx["product"],
                    tx["category"],
                    tx.get("zone_id"),
                    float(tx["quantity"]),
                    float(tx["unit_price_try"]),
                    float(tx["total_try"]),
                )
                for tx in transactions
            ],
        )
    return upload_id


def list_pos_uploads_db(db_path: Path | None = None) -> list[dict[str, Any]]:
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id AS upload_id, filename, camera_id, rows_ingested,
                   total_revenue_try, total_units, date_start, date_end, uploaded_at
            FROM pos_uploads
            ORDER BY id DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def count_pos_transactions(camera_id: str | None = None, db_path: Path | None = None) -> int:
    with db_session(db_path) as conn:
        if camera_id is None:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM pos_transactions").fetchone()
        else:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM pos_transactions WHERE camera_id = ?",
                (camera_id,),
            ).fetchone()
    return int(row["cnt"]) if row else 0


def query_pos_transactions(
    camera_id: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch POS transactions scoped to camera_id, with fallback to store-wide (NULL camera_id) rows."""
    with db_session(db_path) as conn:
        if camera_id is not None:
            rows = conn.execute(
                "SELECT * FROM pos_transactions WHERE camera_id = ? ORDER BY ts ASC, id ASC",
                (camera_id,),
            ).fetchall()
            if not rows:
                rows = conn.execute(
                    "SELECT * FROM pos_transactions WHERE camera_id IS NULL ORDER BY ts ASC, id ASC"
                ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM pos_transactions ORDER BY ts ASC, id ASC"
            ).fetchall()
    return [dict(r) for r in rows]
