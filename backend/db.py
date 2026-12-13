"""SQLite persistence layer for Retail Vision AI v3."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def default_settings() -> dict[str, Any]:
    return {
        "conf_threshold": 0.28,
        "service_wait_alert_sec": 180.0,
        "min_session_for_clean_sec": 45.0,
        "occupy_debounce_sec": 0.8,
        "vacate_debounce_sec": 2.5,
        "expected_table_dwell_sec": 1800.0,
        "queue_wait_alert_sec": 90.0,
        "queue_abandon_min_sec": 20.0,
        "browse_min_sec": 0.8,
        "browse_max_speed_norm": 0.12,
        "tracking_anchor": "head",
        "dynamic_queue_enabled": True,
        "queue_distance_norm": 0.95,
        "checkout_anchor": None,
        "homography_quad": None,
        "pose_enabled": True,
        "sahi_enabled": True,
        "depth_enabled": True,
        "sensor_fusion_enabled": True,
        "video_scan_mode": "full",
        "alert_webhook_url": "",
        "analysis_fps": 0.0,
        "long_video_samples": 3600,
    }


def init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS camera_runs (
                camera_id TEXT PRIMARY KEY,
                camera_name TEXT NOT NULL,
                profile TEXT NOT NULL,
                source_type TEXT NOT NULL,
                unique_visitors INTEGER NOT NULL,
                current_occupancy INTEGER NOT NULL,
                peak_occupancy INTEGER NOT NULL,
                avg_dwell_sec REAL NOT NULL,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS camera_layouts (
                camera_id TEXT PRIMARY KEY,
                camera_name TEXT NOT NULL,
                profile TEXT NOT NULL,
                regions_json TEXT NOT NULL,
                door_line_json TEXT,
                settings_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS pos_uploads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                camera_id TEXT,
                rows_ingested INTEGER NOT NULL,
                total_revenue_try REAL NOT NULL,
                uploaded_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS pos_transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                upload_id INTEGER NOT NULL,
                camera_id TEXT,
                tx_timestamp TEXT NOT NULL,
                hour_label TEXT NOT NULL,
                product_name TEXT NOT NULL,
                category TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                unit_price_try REAL NOT NULL,
                total_try REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS camera_memory (
                camera_id TEXT PRIMARY KEY,
                memory_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT NOT NULL,
                camera_name TEXT NOT NULL,
                profile TEXT NOT NULL,
                video_duration_sec REAL NOT NULL,
                scan_mode TEXT NOT NULL,
                processed_frames INTEGER NOT NULL,
                unique_visitors INTEGER NOT NULL,
                peak_occupancy INTEGER NOT NULL,
                avg_dwell_sec REAL NOT NULL,
                peak_queue INTEGER NOT NULL,
                door_entries INTEGER NOT NULL,
                door_exits INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS alerts_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT NOT NULL,
                severity TEXT NOT NULL,
                category TEXT NOT NULL,
                title TEXT NOT NULL,
                detail TEXT NOT NULL,
                timestamp_label TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )


def save_snapshot(db_path: Path, snap: dict[str, Any]) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO camera_runs
                (camera_id, camera_name, profile, source_type, unique_visitors,
                 current_occupancy, peak_occupancy, avg_dwell_sec, payload_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(camera_id) DO UPDATE SET
                camera_name=excluded.camera_name,
                profile=excluded.profile,
                source_type=excluded.source_type,
                unique_visitors=excluded.unique_visitors,
                current_occupancy=excluded.current_occupancy,
                peak_occupancy=excluded.peak_occupancy,
                avg_dwell_sec=excluded.avg_dwell_sec,
                payload_json=excluded.payload_json,
                updated_at=excluded.updated_at
            """,
            (
                snap["camera_id"],
                snap["camera_name"],
                snap["profile"],
                snap.get("source_type", "video"),
                int(snap.get("unique_visitors", 0)),
                int(snap.get("current_occupancy", 0)),
                int(snap.get("peak_occupancy", 0)),
                float(snap.get("avg_dwell_sec", 0.0)),
                json.dumps(snap, ensure_ascii=False),
                snap.get("updated_at") or datetime.now(UTC).isoformat(),
            ),
        )


def get_snapshot(db_path: Path, camera_id: str) -> dict[str, Any] | None:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT payload_json FROM camera_runs WHERE camera_id = ?",
            (camera_id,),
        ).fetchone()
    return json.loads(row[0]) if row else None


def list_cameras(db_path: Path) -> list[dict[str, Any]]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT camera_id, camera_name, profile, source_type,
                   unique_visitors, current_occupancy, peak_occupancy,
                   avg_dwell_sec, updated_at
            FROM camera_runs
            ORDER BY updated_at DESC
            """
        ).fetchall()
    return [
        {
            "camera_id": r[0],
            "camera_name": r[1],
            "profile": r[2],
            "source_type": r[3],
            "unique_visitors": r[4],
            "current_occupancy": r[5],
            "peak_occupancy": r[6],
            "avg_dwell_sec": r[7],
            "updated_at": r[8],
        }
        for r in rows
    ]


def delete_camera(db_path: Path, camera_id: str) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM camera_runs WHERE camera_id = ?", (camera_id,))
        conn.execute("DELETE FROM camera_layouts WHERE camera_id = ?", (camera_id,))


def save_layout(db_path: Path, layout: dict[str, Any]) -> None:
    now = datetime.now(UTC).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO camera_layouts
                (camera_id, camera_name, profile, regions_json, door_line_json, settings_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(camera_id) DO UPDATE SET
                camera_name=excluded.camera_name,
                profile=excluded.profile,
                regions_json=excluded.regions_json,
                door_line_json=excluded.door_line_json,
                settings_json=excluded.settings_json,
                updated_at=excluded.updated_at
            """,
            (
                layout["camera_id"],
                layout.get("camera_name", layout["camera_id"]),
                layout.get("profile", "cafe"),
                json.dumps(layout.get("regions", []), ensure_ascii=False),
                json.dumps(layout["door_line"], ensure_ascii=False)
                if layout.get("door_line")
                else None,
                json.dumps({**default_settings(), **(layout.get("settings") or {})}, ensure_ascii=False),
                now,
            ),
        )


def get_layout(db_path: Path, camera_id: str) -> dict[str, Any] | None:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT camera_id, camera_name, profile, regions_json, door_line_json, settings_json
            FROM camera_layouts WHERE camera_id = ?
            """,
            (camera_id,),
        ).fetchone()
    if not row:
        return None
    return {
        "camera_id": row[0],
        "camera_name": row[1],
        "profile": row[2],
        "regions": json.loads(row[3]) if row[3] else [],
        "door_line": json.loads(row[4]) if row[4] else None,
        "settings": {**default_settings(), **(json.loads(row[5]) if row[5] else {})},
    }


def insert_pos_upload(
    db_path: Path,
    filename: str,
    camera_id: str | None,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    now = datetime.now(UTC).isoformat()
    total_rev = round(sum(float(r["total_try"]) for r in rows), 2)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO pos_uploads (filename, camera_id, rows_ingested, total_revenue_try, uploaded_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (filename, camera_id, len(rows), total_rev, now),
        )
        upload_id = cur.lastrowid
        conn.executemany(
            """
            INSERT INTO pos_transactions
                (upload_id, camera_id, tx_timestamp, hour_label, product_name,
                 category, quantity, unit_price_try, total_try)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    upload_id,
                    camera_id,
                    r["tx_timestamp"],
                    r["hour_label"],
                    r["product_name"],
                    r["category"],
                    int(r["quantity"]),
                    float(r["unit_price_try"]),
                    float(r["total_try"]),
                )
                for r in rows
            ],
        )
    return {
        "id": upload_id,
        "filename": filename,
        "camera_id": camera_id,
        "rows_ingested": len(rows),
        "total_revenue_try": total_rev,
        "uploaded_at": now,
    }


def list_pos_uploads(db_path: Path) -> list[dict[str, Any]]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, filename, camera_id, rows_ingested, total_revenue_try, uploaded_at
            FROM pos_uploads ORDER BY id DESC
            """
        ).fetchall()
    return [
        {
            "id": r[0],
            "filename": r[1],
            "camera_id": r[2],
            "rows_ingested": r[3],
            "total_revenue_try": r[4],
            "uploaded_at": r[5],
        }
        for r in rows
    ]


def query_pos_transactions(db_path: Path, camera_id: str | None = None) -> list[dict[str, Any]]:
    with sqlite3.connect(db_path) as conn:
        if camera_id:
            rows = conn.execute(
                """
                SELECT tx_timestamp, hour_label, product_name, category, quantity, unit_price_try, total_try
                FROM pos_transactions WHERE camera_id = ?
                """,
                (camera_id,),
            ).fetchall()
            if not rows:
                rows = conn.execute(
                    """
                    SELECT tx_timestamp, hour_label, product_name, category, quantity, unit_price_try, total_try
                    FROM pos_transactions
                    """
                ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT tx_timestamp, hour_label, product_name, category, quantity, unit_price_try, total_try
                FROM pos_transactions
                """
            ).fetchall()
    return [
        {
            "tx_timestamp": r[0],
            "hour_label": r[1],
            "product_name": r[2],
            "category": r[3],
            "quantity": int(r[4]),
            "unit_price_try": float(r[5]),
            "total_try": float(r[6]),
        }
        for r in rows
    ]


def count_pos_transactions(db_path: Path) -> int:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) FROM pos_transactions").fetchone()
    return int(row[0]) if row else 0


def get_camera_memory(db_path: Path, camera_id: str) -> dict[str, Any] | None:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT memory_json FROM camera_memory WHERE camera_id = ?",
            (camera_id,),
        ).fetchone()
    return json.loads(row[0]) if row else None


def save_camera_memory(db_path: Path, camera_id: str, memory: dict[str, Any]) -> None:
    now = datetime.now(UTC).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO camera_memory (camera_id, memory_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(camera_id) DO UPDATE SET
                memory_json=excluded.memory_json,
                updated_at=excluded.updated_at
            """,
            (camera_id, json.dumps(memory, ensure_ascii=False), now),
        )


def insert_analysis_history(db_path: Path, rec: dict[str, Any]) -> None:
    now = datetime.now(UTC).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO analysis_history
                (camera_id, camera_name, profile, video_duration_sec, scan_mode,
                 processed_frames, unique_visitors, peak_occupancy, avg_dwell_sec,
                 peak_queue, door_entries, door_exits, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(rec["camera_id"]),
                str(rec.get("camera_name", rec["camera_id"])),
                str(rec.get("profile", "cafe")),
                float(rec.get("video_duration_sec", 0.0)),
                str(rec.get("scan_mode", "full")),
                int(rec.get("processed_frames", 0)),
                int(rec.get("unique_visitors", 0)),
                int(rec.get("peak_occupancy", 0)),
                float(rec.get("avg_dwell_sec", 0.0)),
                int(rec.get("peak_queue", 0)),
                int(rec.get("door_entries", 0)),
                int(rec.get("door_exits", 0)),
                now,
            ),
        )


def list_analysis_history(db_path: Path, camera_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    with sqlite3.connect(db_path) as conn:
        if camera_id:
            rows = conn.execute(
                """
                SELECT id, camera_id, camera_name, profile, video_duration_sec, scan_mode,
                       processed_frames, unique_visitors, peak_occupancy, avg_dwell_sec,
                       peak_queue, door_entries, door_exits, created_at
                FROM analysis_history WHERE camera_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (camera_id, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, camera_id, camera_name, profile, video_duration_sec, scan_mode,
                       processed_frames, unique_visitors, peak_occupancy, avg_dwell_sec,
                       peak_queue, door_entries, door_exits, created_at
                FROM analysis_history ORDER BY id DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
    return [
        {
            "id": int(r[0]),
            "camera_id": r[1],
            "camera_name": r[2],
            "profile": r[3],
            "video_duration_sec": float(r[4]),
            "scan_mode": r[5],
            "processed_frames": int(r[6]),
            "unique_visitors": int(r[7]),
            "peak_occupancy": int(r[8]),
            "avg_dwell_sec": float(r[9]),
            "peak_queue": int(r[10]),
            "door_entries": int(r[11]),
            "door_exits": int(r[12]),
            "created_at": r[13],
        }
        for r in rows
    ]


def insert_alerts_history(db_path: Path, camera_id: str, alerts: list[dict[str, Any]]) -> None:
    if not alerts:
        return
    now = datetime.now(UTC).isoformat()
    with sqlite3.connect(db_path) as conn:
        for a in alerts[:30]:
            conn.execute(
                """
                INSERT INTO alerts_history
                    (camera_id, severity, category, title, detail, timestamp_label, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    camera_id,
                    str(a.get("severity", "info")),
                    str(a.get("category", "Sistem")),
                    str(a.get("title", "Uyari")),
                    str(a.get("detail", "")),
                    str(a.get("timestamp_label", "00:00")),
                    now,
                ),
            )


def list_alerts_history(db_path: Path, camera_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    with sqlite3.connect(db_path) as conn:
        if camera_id:
            rows = conn.execute(
                """
                SELECT id, camera_id, severity, category, title, detail, timestamp_label, created_at
                FROM alerts_history WHERE camera_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (camera_id, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, camera_id, severity, category, title, detail, timestamp_label, created_at
                FROM alerts_history ORDER BY id DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
    return [
        {
            "id": int(r[0]),
            "camera_id": r[1],
            "severity": r[2],
            "category": r[3],
            "title": r[4],
            "detail": r[5],
            "timestamp_label": r[6],
            "created_at": r[7],
        }
        for r in rows
    ]
