//! Single-source-of-truth SQLite WAL repository (`retail_vision_v2.db`).

use std::path::Path;

use analytics_domain::models::{
    AnalyticsSettings, BusinessProfile, DoorLineConfig, RegionConfig, SpatialAnalyticsSnapshot,
};
use analytics_domain::pos_fusion::PosTransactionRow;
use anyhow::Result;
use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraListItem {
    pub camera_id: String,
    pub camera_name: String,
    pub profile: BusinessProfile,
    pub source_type: String,
    pub unique_visitors: u32,
    pub current_occupancy: u32,
    pub peak_occupancy: u32,
    pub avg_dwell_sec: f32,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredLayout {
    pub camera_id: String,
    pub camera_name: String,
    pub profile: BusinessProfile,
    pub regions: Vec<RegionConfig>,
    pub door_line: Option<DoorLineConfig>,
    pub settings: AnalyticsSettings,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PosUploadRecord {
    pub id: i64,
    pub filename: String,
    pub camera_id: Option<String>,
    pub rows_ingested: usize,
    pub total_revenue_try: f32,
    pub uploaded_at: String,
}

pub fn open_db(path: &Path) -> Result<Connection> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let conn = Connection::open(path)?;
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    conn.pragma_update(None, "foreign_keys", "ON")?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    Ok(conn)
}

pub fn init_db(path: &Path) -> Result<()> {
    let conn = open_db(path)?;
    conn.execute_batch(
        "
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
            upload_id INTEGER NOT NULL REFERENCES pos_uploads(id) ON DELETE CASCADE,
            camera_id TEXT,
            order_id TEXT NOT NULL,
            ts TEXT NOT NULL,
            hour_bucket TEXT NOT NULL,
            product TEXT NOT NULL,
            category TEXT NOT NULL,
            zone_id TEXT,
            quantity REAL NOT NULL,
            unit_price_try REAL NOT NULL,
            total_try REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_pos_tx_cam ON pos_transactions(camera_id);
        ",
    )?;
    Ok(())
}

pub fn delete_camera(db_path: &Path, camera_id: &str) -> Result<bool> {
    let conn = open_db(db_path)?;
    let n1 = conn.execute("DELETE FROM camera_runs WHERE camera_id = ?1", params![camera_id])?;
    let n2 = conn.execute("DELETE FROM camera_layouts WHERE camera_id = ?1", params![camera_id])?;
    let _ = conn.execute("DELETE FROM pos_transactions WHERE camera_id = ?1", params![camera_id]);
    let _ = conn.execute("DELETE FROM pos_uploads WHERE camera_id = ?1", params![camera_id]);
    Ok(n1 > 0 || n2 > 0)
}

pub fn save_snapshot(db_path: &Path, snap: &SpatialAnalyticsSnapshot) -> Result<()> {
    let conn = open_db(db_path)?;
    let json = serde_json::to_string(snap)?;
    conn.execute(
        "INSERT INTO camera_runs (
            camera_id, camera_name, profile, source_type,
            unique_visitors, current_occupancy, peak_occupancy, avg_dwell_sec,
            payload_json, updated_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
        ON CONFLICT(camera_id) DO UPDATE SET
            camera_name = excluded.camera_name,
            profile = excluded.profile,
            source_type = excluded.source_type,
            unique_visitors = excluded.unique_visitors,
            current_occupancy = excluded.current_occupancy,
            peak_occupancy = excluded.peak_occupancy,
            avg_dwell_sec = excluded.avg_dwell_sec,
            payload_json = excluded.payload_json,
            updated_at = excluded.updated_at",
        params![
            snap.camera_id,
            snap.camera_name,
            snap.profile.as_str(),
            snap.source_type,
            snap.unique_visitors,
            snap.current_occupancy,
            snap.peak_occupancy,
            snap.avg_dwell_sec,
            json,
            snap.updated_at,
        ],
    )?;
    Ok(())
}

pub fn list_cameras(db_path: &Path) -> Result<Vec<CameraListItem>> {
    let conn = open_db(db_path)?;
    let mut stmt = conn.prepare(
        "SELECT camera_id, camera_name, profile, source_type,
                unique_visitors, current_occupancy, peak_occupancy, avg_dwell_sec, updated_at
         FROM camera_runs ORDER BY updated_at DESC",
    )?;
    let rows = stmt.query_map([], |r| {
        let p_str: String = r.get(2)?;
        let profile = if p_str == "market" {
            BusinessProfile::Market
        } else {
            BusinessProfile::Cafe
        };
        Ok(CameraListItem {
            camera_id: r.get(0)?,
            camera_name: r.get(1)?,
            profile,
            source_type: r.get(3)?,
            unique_visitors: r.get(4)?,
            current_occupancy: r.get(5)?,
            peak_occupancy: r.get(6)?,
            avg_dwell_sec: r.get(7)?,
            updated_at: r.get(8)?,
        })
    })?;
    let mut out = Vec::new();
    for item in rows {
        out.push(item?);
    }
    Ok(out)
}

pub fn get_snapshot(db_path: &Path, camera_id: &str) -> Result<Option<SpatialAnalyticsSnapshot>> {
    let conn = open_db(db_path)?;
    let raw: Option<String> = conn
        .query_row(
            "SELECT payload_json FROM camera_runs WHERE camera_id = ?1",
            params![camera_id],
            |r| r.get(0),
        )
        .optional()?;
    match raw {
        Some(j) => Ok(Some(serde_json::from_str(&j)?)),
        None => Ok(None),
    }
}

pub fn save_layout(db_path: &Path, layout: &StoredLayout) -> Result<()> {
    let conn = open_db(db_path)?;
    let regions_json = serde_json::to_string(&layout.regions)?;
    let door_json = match &layout.door_line {
        Some(d) => Some(serde_json::to_string(d)?),
        None => None,
    };
    let settings_json = serde_json::to_string(&layout.settings)?;
    conn.execute(
        "INSERT INTO camera_layouts (
            camera_id, camera_name, profile, regions_json, door_line_json, settings_json, updated_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
        ON CONFLICT(camera_id) DO UPDATE SET
            camera_name = excluded.camera_name,
            profile = excluded.profile,
            regions_json = excluded.regions_json,
            door_line_json = excluded.door_line_json,
            settings_json = excluded.settings_json,
            updated_at = excluded.updated_at",
        params![
            layout.camera_id,
            layout.camera_name,
            layout.profile.as_str(),
            regions_json,
            door_json,
            settings_json,
            Utc::now().to_rfc3339(),
        ],
    )?;
    Ok(())
}

pub fn get_layout(db_path: &Path, camera_id: &str) -> Result<Option<StoredLayout>> {
    let conn = open_db(db_path)?;
    let row: Option<(String, String, String, Option<String>, String)> = conn
        .query_row(
            "SELECT camera_name, profile, regions_json, door_line_json, settings_json
             FROM camera_layouts WHERE camera_id = ?1",
            params![camera_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
        )
        .optional()?;
    let Some((camera_name, p_str, r_json, d_json, s_json)) = row else {
        return Ok(None);
    };
    let profile = if p_str == "market" {
        BusinessProfile::Market
    } else {
        BusinessProfile::Cafe
    };
    let regions: Vec<RegionConfig> = serde_json::from_str(&r_json)?;
    let door_line: Option<DoorLineConfig> = match d_json {
        Some(s) => serde_json::from_str(&s)?,
        None => None,
    };
    let settings: AnalyticsSettings = serde_json::from_str(&s_json)?;
    Ok(Some(StoredLayout {
        camera_id: camera_id.to_string(),
        camera_name,
        profile,
        regions,
        door_line,
        settings,
    }))
}

pub fn insert_pos_upload(
    db_path: &Path,
    filename: &str,
    camera_id: Option<&str>,
    rows: &[PosTransactionRow],
) -> Result<PosUploadRecord> {
    let mut conn = open_db(db_path)?;
    let tx = conn.transaction()?;
    let total_rev: f32 = rows.iter().map(|r| r.total_try).sum();
    let total_rev = (total_rev * 100.0).round() / 100.0;
    let uploaded_at = Utc::now().to_rfc3339();

    tx.execute(
        "INSERT INTO pos_uploads (filename, camera_id, rows_ingested, total_revenue_try, uploaded_at)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![filename, camera_id, rows.len() as i64, total_rev, uploaded_at],
    )?;
    let upload_id = tx.last_insert_rowid();

    {
        let mut stmt = tx.prepare(
            "INSERT INTO pos_transactions (
                upload_id, camera_id, order_id, ts, hour_bucket, product, category, zone_id,
                quantity, unit_price_try, total_try
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        )?;
        for r in rows {
            stmt.execute(params![
                upload_id,
                camera_id,
                r.order_id,
                r.timestamp,
                r.hour_bucket,
                r.product,
                r.category,
                r.zone_id,
                r.quantity,
                r.unit_price_try,
                r.total_try,
            ])?;
        }
    }
    tx.commit()?;

    Ok(PosUploadRecord {
        id: upload_id,
        filename: filename.to_string(),
        camera_id: camera_id.map(ToString::to_string),
        rows_ingested: rows.len(),
        total_revenue_try: total_rev,
        uploaded_at,
    })
}

pub fn list_pos_uploads(db_path: &Path) -> Result<Vec<PosUploadRecord>> {
    let conn = open_db(db_path)?;
    let mut stmt = conn.prepare(
        "SELECT id, filename, camera_id, rows_ingested, total_revenue_try, uploaded_at
         FROM pos_uploads ORDER BY id DESC",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok(PosUploadRecord {
            id: r.get(0)?,
            filename: r.get(1)?,
            camera_id: r.get(2)?,
            rows_ingested: r.get::<_, i64>(3)? as usize,
            total_revenue_try: r.get(4)?,
            uploaded_at: r.get(5)?,
        })
    })?;
    let mut out = Vec::new();
    for item in rows {
        out.push(item?);
    }
    Ok(out)
}

pub fn query_pos_transactions(
    db_path: &Path,
    camera_id: Option<&str>,
) -> Result<Vec<PosTransactionRow>> {
    let conn = open_db(db_path)?;
    let mut out = Vec::new();
    let sql = if camera_id.is_some() {
        "SELECT order_id, ts, hour_bucket, product, category, zone_id, quantity, unit_price_try, total_try
         FROM pos_transactions WHERE camera_id = ?1 OR camera_id IS NULL ORDER BY ts ASC"
    } else {
        "SELECT order_id, ts, hour_bucket, product, category, zone_id, quantity, unit_price_try, total_try
         FROM pos_transactions ORDER BY ts ASC"
    };

    let mut stmt = conn.prepare(sql)?;
    let map_row = |r: &rusqlite::Row<'_>| {
        Ok(PosTransactionRow {
            order_id: r.get(0)?,
            timestamp: r.get(1)?,
            hour_bucket: r.get(2)?,
            product: r.get(3)?,
            category: r.get(4)?,
            zone_id: r.get(5)?,
            quantity: r.get(6)?,
            unit_price_try: r.get(7)?,
            total_try: r.get(8)?,
        })
    };

    if let Some(cid) = camera_id {
        for item in stmt.query_map(params![cid], map_row)? {
            out.push(item?);
        }
    } else {
        for item in stmt.query_map([], map_row)? {
            out.push(item?);
        }
    }
    Ok(out)
}

pub fn count_pos_transactions(db_path: &Path) -> u64 {
    open_db(db_path)
        .ok()
        .and_then(|c| {
            c.query_row("SELECT COUNT(*) FROM pos_transactions", [], |r| {
                r.get::<_, i64>(0)
            })
            .ok()
        })
        .unwrap_or(0) as u64
}
