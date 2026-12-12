//! Modular Axum 0.8 REST, MJPEG, and WebSocket route handlers.

use std::sync::Arc;

use analytics_domain::engine::starter_regions;
use analytics_domain::geometry::validate_polygon;
use analytics_domain::models::{
    AnalyticsSettings, BusinessProfile, DoorLineConfig, RegionConfig, TableStatus,
};
use analytics_domain::pos_fusion::{export_eod_csv, parse_pos_csv, summarize_pos};
use axum::body::{Body, Bytes};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Multipart, Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use uuid::Uuid;
use vision_core::privacy::decode_jpeg;

use crate::db::{self, StoredLayout};
use crate::pipeline_runner::{
    apply_sensor_packet, run_video_file_analysis, run_video_file_analysis_tracked,
    seed_demo_scenario, start_live_worker, stop_live_worker,
};
use crate::state::{AnalysisJobEntry, AnalysisJobStatus, AppState};

type ApiResult<T> = Result<T, (StatusCode, Json<serde_json::Value>)>;

fn api_err(code: StatusCode, msg: impl Into<String>) -> (StatusCode, Json<serde_json::Value>) {
    (code, Json(serde_json::json!({ "detail": msg.into() })))
}

pub fn build_api_router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/v1/health", get(get_health))
        .route("/api/v1/cameras", get(get_cameras))
        .route("/api/v1/cameras/demo-seed", post(post_demo_seed))
        .route(
            "/api/v1/cameras/{id}",
            get(get_camera_detail).delete(delete_camera_handler),
        )
        .route("/api/v1/cameras/{id}/layout", get(get_layout).put(put_layout))
        .route(
            "/api/v1/cameras/{id}/settings",
            get(get_settings).put(put_settings),
        )
        .route(
            "/api/v1/cameras/{id}/tables/{table_id}/clean",
            post(post_clean_table),
        )
        .route("/api/v1/cameras/{id}/reanalyze", post(post_reanalyze))
        .route(
            "/api/v1/cameras/{id}/reanalyze/start",
            post(post_reanalyze_start),
        )
        .route("/api/v1/cameras/{id}/snapshot", get(get_snapshot_jpg))
        .route("/api/v1/analyze", post(post_analyze_upload))
        .route("/api/v1/analyze/start", post(post_analyze_start))
        .route("/api/v1/jobs/{job_id}", get(get_job_status))
        .route("/api/v1/jobs/{job_id}/cancel", post(post_job_cancel))
        .route("/api/v1/kvkk/detect-heads", post(post_kvkk_detect_heads))
        .route("/api/v1/live/raw-videos", get(get_raw_videos))
        .route("/api/v1/live/status", get(get_live_status))
        .route("/api/v1/live/start", post(post_live_start))
        .route("/api/v1/live/stop", post(post_live_stop))
        .route("/api/v1/live/push-frame", post(post_live_push_frame))
        .route("/api/v1/live/stream/{id}", get(get_live_mjpeg))
        .route("/api/v1/sensors/status", get(get_sensors_status))
        .route("/api/v1/sensors/ingest", post(post_sensors_ingest))
        .route("/api/v1/pos/upload", post(post_pos_upload))
        .route("/api/v1/pos/uploads", get(get_pos_uploads))
        .route("/api/v1/pos/summary", get(get_pos_summary))
        .route("/api/v1/reports/daily-export", get(get_daily_export))
        .route("/ws/telemetry", get(ws_telemetry))
}

async fn get_health(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let cams = db::list_cameras(&st.db_path).map_or(0, |v| v.len());
    let sensors = st.sensor_hub.snapshot(0);
    Json(serde_json::json!({
        "status": "ok",
        "engine": "retail-vision-v2-rust",
        "process_ram_mb": st.process_ram_mb(),
        "onnx_loaded": st.detector.is_onnx(),
        "model_label": st.detector.model_label(),
        "cameras_ready": cams,
        "pos_records": db::count_pos_transactions(&st.db_path),
        "sensor_packets": sensors.packets_received,
        "power_watts": sensors.env_power.power_watts,
        "fps_per_watt": sensors.env_power.fps_per_watt,
    }))
}

async fn get_cameras(State(st): State<Arc<AppState>>) -> ApiResult<Json<serde_json::Value>> {
    let list = db::list_cameras(&st.db_path)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::json!({ "cameras": list })))
}

#[derive(Deserialize)]
struct DemoSeedReq {
    profile: BusinessProfile,
}

async fn post_demo_seed(
    State(st): State<Arc<AppState>>,
    Json(req): Json<DemoSeedReq>,
) -> ApiResult<Json<serde_json::Value>> {
    let snap = tokio::task::spawn_blocking(move || seed_demo_scenario(&st, req.profile))
        .await
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(snap).unwrap()))
}

#[derive(Deserialize, Default)]
struct CamQuery {
    #[serde(default)]
    demo_mode: bool,
}

async fn get_camera_detail(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Query(q): Query<CamQuery>,
) -> ApiResult<Json<serde_json::Value>> {
    let mut snap = db::get_snapshot(&st.db_path, &id)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| api_err(StatusCode::NOT_FOUND, format!("Kamera bulunamadi: {}", id)))?;

    let pos_txs = db::query_pos_transactions(&st.db_path, Some(&id)).unwrap_or_default();
    let pos_sum = summarize_pos(&pos_txs, snap.unique_visitors, q.demo_mode);
    snap.pos_source = pos_sum.source.clone();
    if pos_sum.source == "csv" {
        if let Some(cafe) = &mut snap.cafe {
            if cafe.tables_total > 0 {
                let hrs = pos_sum.active_hours.max(1) as f32;
                cafe.revpash_try = Some(
                    ((pos_sum.total_revenue_try / ((cafe.tables_total as f32) * hrs)) * 100.0)
                        .round()
                        / 100.0,
                );
            }
        }
    }
    Ok(Json(serde_json::to_value(snap).unwrap()))
}

async fn delete_camera_handler(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> ApiResult<Json<serde_json::Value>> {
    if let Some(prev) = db::get_snapshot(&st.db_path, &id).ok().flatten() {
        if prev.has_source_video && !prev.source_video.is_empty() {
            let _ = std::fs::remove_file(st.raw_dir.join(&prev.source_video));
        }
    }
    let _ = std::fs::remove_file(st.processed_dir.join(format!("snapshot_{}.jpg", id)));
    let _ = std::fs::remove_file(st.processed_dir.join(format!("heatmap_{}.png", id)));
    st.latest_jpegs.write().remove(&id);
    let deleted = db::delete_camera(&st.db_path, &id)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::json!({ "deleted": deleted, "camera_id": id })))
}

async fn get_layout(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> ApiResult<Json<StoredLayout>> {
    if let Some(l) = db::get_layout(&st.db_path, &id)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    {
        return Ok(Json(l));
    }
    let snap = db::get_snapshot(&st.db_path, &id)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| api_err(StatusCode::NOT_FOUND, "Kamera bulunamadi"))?;
    Ok(Json(StoredLayout {
        camera_id: id,
        camera_name: snap.camera_name,
        profile: snap.profile,
        regions: starter_regions(snap.profile),
        door_line: None,
        settings: AnalyticsSettings::default(),
    }))
}

#[derive(Deserialize)]
struct UpdateLayoutReq {
    profile: BusinessProfile,
    regions: Vec<RegionConfig>,
    door_line: Option<DoorLineConfig>,
}

async fn put_layout(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(req): Json<UpdateLayoutReq>,
) -> ApiResult<Json<StoredLayout>> {
    for r in &req.regions {
        validate_polygon(&r.polygon)
            .map_err(|msg| api_err(StatusCode::UNPROCESSABLE_ENTITY, msg))?;
    }
    let prev = db::get_layout(&st.db_path, &id)
        .ok()
        .flatten();
    let updated = StoredLayout {
        camera_id: id.clone(),
        camera_name: prev
            .as_ref()
            .map(|p| p.camera_name.clone())
            .unwrap_or_else(|| id.clone()),
        profile: req.profile,
        regions: req.regions.clone(),
        door_line: req.door_line.clone(),
        settings: prev.map(|p| p.settings).unwrap_or_default(),
    };
    db::save_layout(&st.db_path, &updated)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    // Hot-reload active live stream if matching
    if let Some(ctrl) = st.live_control.read().as_ref() {
        let mut sess = ctrl.session.lock();
        if sess.camera_id == id {
            sess.reload_layout(req.profile, req.regions, req.door_line);
        }
    }
    Ok(Json(updated))
}

async fn get_settings(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> ApiResult<Json<AnalyticsSettings>> {
    let settings = db::get_layout(&st.db_path, &id)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map(|l| l.settings)
        .unwrap_or_default();
    Ok(Json(settings))
}

async fn put_settings(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(settings): Json<AnalyticsSettings>,
) -> ApiResult<Json<AnalyticsSettings>> {
    if !(0.15..=0.90).contains(&settings.conf_threshold) {
        return Err(api_err(
            StatusCode::UNPROCESSABLE_ENTITY,
            "conf_threshold [0.15, 0.90] araliginda olmalidir.",
        ));
    }
    if !(0.01..=0.50).contains(&settings.browse_max_speed_norm) {
        return Err(api_err(
            StatusCode::UNPROCESSABLE_ENTITY,
            "browse_max_speed_norm [0.01, 0.50] araliginda olmalidir.",
        ));
    }
    let mut layout = db::get_layout(&st.db_path, &id)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .unwrap_or_else(|| StoredLayout {
            camera_id: id.clone(),
            camera_name: id.clone(),
            profile: BusinessProfile::Cafe,
            regions: starter_regions(BusinessProfile::Cafe),
            door_line: None,
            settings: settings.clone(),
        });
    layout.settings = settings.clone();
    db::save_layout(&st.db_path, &layout)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    if let Some(ctrl) = st.live_control.read().as_ref() {
        let mut sess = ctrl.session.lock();
        if sess.camera_id == id {
            sess.reload_settings(settings.clone());
        }
    }
    Ok(Json(settings))
}

async fn post_clean_table(
    State(st): State<Arc<AppState>>,
    Path((id, table_id)): Path<(String, String)>,
) -> ApiResult<Json<serde_json::Value>> {
    let mut live_updated = false;
    if let Some(ctrl) = st.live_control.read().as_ref() {
        let mut sess = ctrl.session.lock();
        if sess.camera_id == id {
            live_updated = sess.mark_table_cleaned(&table_id);
            let acts = sess.drain_pending_actions();
            st.sensor_hub.dispatch_actions(acts);
        }
    }

    if let Some(mut snap) = db::get_snapshot(&st.db_path, &id)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    {
        if let Some(cafe) = &mut snap.cafe {
            if let Some(t) = cafe.tables.iter_mut().find(|t| t.table_id == table_id) {
                t.status = TableStatus::Empty;
                t.needs_service = false;
                t.waiter_call_active = false;
                t.led_color = "green".to_string();
            }
            cafe.tables_empty = cafe
                .tables
                .iter()
                .filter(|t| t.status == TableStatus::Empty)
                .count() as u32;
            cafe.tables_needs_cleaning = cafe
                .tables
                .iter()
                .filter(|t| t.status == TableStatus::NeedsCleaning)
                .count() as u32;
        }
        db::save_snapshot(&st.db_path, &snap)
            .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        st.broadcast_event("camera_updated", serde_json::to_value(&snap).unwrap());
    }

    Ok(Json(serde_json::json!({
        "camera_id": id,
        "table_id": table_id,
        "status": "empty",
        "live_updated": live_updated
    })))
}

async fn post_reanalyze(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> ApiResult<Json<serde_json::Value>> {
    let prev = db::get_snapshot(&st.db_path, &id)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| api_err(StatusCode::NOT_FOUND, "Kamera bulunamadi"))?;
    if !prev.has_source_video {
        return Err(api_err(
            StatusCode::BAD_REQUEST,
            "Bu kamera canli/simulasyon kaynagidir; dosya yeniden analizi yapilamaz.",
        ));
    }
    let video_path = st.raw_dir.join(&prev.source_video);
    if !video_path.is_file() {
        return Err(api_err(
            StatusCode::NOT_FOUND,
            "Ham video dosyasi data/raw icinde bulunamadi.",
        ));
    }
    let layout_profile = db::get_layout(&st.db_path, &id)
        .ok()
        .flatten()
        .map(|l| l.profile)
        .unwrap_or(prev.profile);
    let cam_name = prev.camera_name.clone();
    let snap = tokio::task::spawn_blocking(move || {
        run_video_file_analysis(&st, &video_path, &id, &cam_name, layout_profile, 240)
    })
    .await
    .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(serde_json::to_value(snap).unwrap()))
}

async fn get_snapshot_jpg(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> ApiResult<Response> {
    if let Some(bytes) = st.latest_jpegs.read().get(&id).cloned() {
        return Ok(([(header::CONTENT_TYPE, "image/jpeg")], bytes).into_response());
    }
    let path = st.processed_dir.join(format!("snapshot_{}.jpg", id));
    let bytes = std::fs::read(&path)
        .map_err(|_| api_err(StatusCode::NOT_FOUND, "Snapshot henuz hazir degil."))?;
    Ok(([(header::CONTENT_TYPE, "image/jpeg")], bytes).into_response())
}

async fn post_analyze_upload(
    State(st): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> ApiResult<Json<serde_json::Value>> {
    use tokio::io::AsyncWriteExt;

    let mut camera_name = "Yuklenen Kamera".to_string();
    let mut profile = BusinessProfile::Cafe;
    let mut analysis_fps = 0.0f32;
    let mut file_name = "upload.mp4".to_string();
    let tmp_id = Uuid::new_v4().simple().to_string();
    let tmp_path = st.raw_dir.join(format!(".tmp_upload_{}.part", tmp_id));
    let mut total_written: u64 = 0;

    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|e| api_err(StatusCode::BAD_REQUEST, e.to_string()))?
    {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "camera_name" => {
                if let Ok(t) = field.text().await {
                    if !t.trim().is_empty() {
                        camera_name = t.trim().to_string();
                    }
                }
            }
            "profile" | "mode" => {
                if let Ok(t) = field.text().await {
                    if t.trim().eq_ignore_ascii_case("market") {
                        profile = BusinessProfile::Market;
                    }
                }
            }
            "analysis_fps" => {
                if let Ok(t) = field.text().await {
                    if let Ok(v) = t.trim().parse::<f32>() {
                        if v.is_finite() && (0.0..=12.0).contains(&v) {
                            analysis_fps = v;
                        }
                    }
                }
            }
            "file" => {
                if let Some(fn_str) = field.file_name() {
                    file_name = fn_str.to_string();
                }
                let mut out_file = tokio::fs::File::create(&tmp_path)
                    .await
                    .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                while let Some(chunk) = field
                    .chunk()
                    .await
                    .map_err(|e| api_err(StatusCode::BAD_REQUEST, e.to_string()))?
                {
                    out_file
                        .write_all(&chunk)
                        .await
                        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                    total_written += chunk.len() as u64;
                }
                out_file
                    .flush()
                    .await
                    .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            }
            _ => {}
        }
    }

    if total_written == 0 {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(api_err(StatusCode::BAD_REQUEST, "Video dosyasi eksik veya bos."));
    }

    let stem: String = std::path::Path::new(&file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("cam")
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
        .take(20)
        .collect();
    let ext = std::path::Path::new(&file_name)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("mp4");
    let uid = &Uuid::new_v4().simple().to_string()[..6];
    let camera_id = format!("cam_{}_{}", stem.trim_matches('_'), uid);
    let dest_name = format!("{}.{}", camera_id, ext);
    let dest_path = st.raw_dir.join(&dest_name);
    if let Err(e) = std::fs::rename(&tmp_path, &dest_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));
    }

    if analysis_fps > 0.0 {
        let mut init_settings = AnalyticsSettings::default();
        init_settings.analysis_fps = analysis_fps;
        let _ = db::save_layout(
            &st.db_path,
            &StoredLayout {
                camera_id: camera_id.clone(),
                camera_name: camera_name.clone(),
                profile,
                regions: Vec::new(),
                door_line: None,
                settings: init_settings,
            },
        );
    }

    let snap = tokio::task::spawn_blocking(move || {
        run_video_file_analysis(&st, &dest_path, &camera_id, &camera_name, profile, 240)
    })
    .await
    .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(serde_json::to_value(snap).unwrap()))
}

async fn post_analyze_start(
    State(st): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> ApiResult<Json<serde_json::Value>> {
    use std::sync::atomic::AtomicBool;
    use tokio::io::AsyncWriteExt;

    let mut camera_name = "Yuklenen Kamera".to_string();
    let mut profile = BusinessProfile::Cafe;
    let mut analysis_fps = 0.0f32;
    let mut file_name = "upload.mp4".to_string();
    let tmp_id = Uuid::new_v4().simple().to_string();
    let tmp_path = st.raw_dir.join(format!(".tmp_upload_{}.part", tmp_id));
    let mut total_written: u64 = 0;

    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|e| api_err(StatusCode::BAD_REQUEST, e.to_string()))?
    {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "camera_name" => {
                if let Ok(t) = field.text().await {
                    if !t.trim().is_empty() {
                        camera_name = t.trim().to_string();
                    }
                }
            }
            "profile" | "mode" => {
                if let Ok(t) = field.text().await {
                    if t.trim().eq_ignore_ascii_case("market") {
                        profile = BusinessProfile::Market;
                    }
                }
            }
            "analysis_fps" => {
                if let Ok(t) = field.text().await {
                    if let Ok(v) = t.trim().parse::<f32>() {
                        if v.is_finite() && (0.0..=12.0).contains(&v) {
                            analysis_fps = v;
                        }
                    }
                }
            }
            "file" => {
                if let Some(fn_str) = field.file_name() {
                    file_name = fn_str.to_string();
                }
                let mut out_file = tokio::fs::File::create(&tmp_path)
                    .await
                    .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                while let Some(chunk) = field
                    .chunk()
                    .await
                    .map_err(|e| api_err(StatusCode::BAD_REQUEST, e.to_string()))?
                {
                    out_file
                        .write_all(&chunk)
                        .await
                        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                    total_written += chunk.len() as u64;
                }
                out_file
                    .flush()
                    .await
                    .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            }
            _ => {}
        }
    }

    if total_written == 0 {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(api_err(StatusCode::BAD_REQUEST, "Video dosyasi eksik veya bos."));
    }

    let stem: String = std::path::Path::new(&file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("cam")
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
        .take(20)
        .collect();
    let ext = std::path::Path::new(&file_name)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("mp4");
    let uid = &Uuid::new_v4().simple().to_string()[..6];
    let camera_id = format!("cam_{}_{}", stem.trim_matches('_'), uid);
    let dest_name = format!("{}.{}", camera_id, ext);
    let dest_path = st.raw_dir.join(&dest_name);
    if let Err(e) = std::fs::rename(&tmp_path, &dest_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));
    }

    if analysis_fps > 0.0 {
        let mut init_settings = AnalyticsSettings::default();
        init_settings.analysis_fps = analysis_fps;
        let _ = db::save_layout(
            &st.db_path,
            &StoredLayout {
                camera_id: camera_id.clone(),
                camera_name: camera_name.clone(),
                profile,
                regions: Vec::new(),
                door_line: None,
                settings: init_settings,
            },
        );
    }

    let job_id = format!("job_{}", &Uuid::new_v4().simple().to_string()[..10]);
    let init_status = AnalysisJobStatus {
        job_id: job_id.clone(),
        camera_id: camera_id.clone(),
        camera_name: camera_name.clone(),
        status: "running".to_string(),
        current_frame: 0,
        total_frames: 0,
        progress_pct: 0.0,
        elapsed_sec: 0.0,
        estimated_total_sec: 0.0,
        remaining_sec: 0.0,
        error: None,
    };
    let entry = Arc::new(AnalysisJobEntry {
        status: parking_lot::RwLock::new(init_status.clone()),
        cancel_flag: Arc::new(AtomicBool::new(false)),
    });
    st.jobs.write().insert(job_id.clone(), entry.clone());

    let st_bg = st.clone();
    let cam_id_bg = camera_id.clone();
    let cam_name_bg = camera_name.clone();
    tokio::task::spawn_blocking(move || {
        let res = run_video_file_analysis_tracked(
            &st_bg,
            &dest_path,
            &cam_id_bg,
            &cam_name_bg,
            profile,
            240,
            Some(entry.clone()),
            true,
        );
        if let Err(err) = res {
            let mut g = entry.status.write();
            if g.status != "cancelled" {
                g.status = "failed".to_string();
                g.error = Some(err.to_string());
            }
        }
    });

    Ok(Json(serde_json::to_value(init_status).unwrap()))
}

async fn post_reanalyze_start(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> ApiResult<Json<serde_json::Value>> {
    use std::sync::atomic::AtomicBool;
    let prev = db::get_snapshot(&st.db_path, &id)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| api_err(StatusCode::NOT_FOUND, "Kamera bulunamadi"))?;
    if !prev.has_source_video {
        return Err(api_err(
            StatusCode::BAD_REQUEST,
            "Bu kamera canli/simulasyon kaynagidir; dosya yeniden analizi yapilamaz.",
        ));
    }
    let video_path = st.raw_dir.join(&prev.source_video);
    if !video_path.is_file() {
        return Err(api_err(
            StatusCode::NOT_FOUND,
            "Ham video dosyasi data/raw icinde bulunamadi.",
        ));
    }
    let layout_profile = db::get_layout(&st.db_path, &id)
        .ok()
        .flatten()
        .map(|l| l.profile)
        .unwrap_or(prev.profile);
    let cam_name = prev.camera_name.clone();

    let job_id = format!("job_{}", &Uuid::new_v4().simple().to_string()[..10]);
    let init_status = AnalysisJobStatus {
        job_id: job_id.clone(),
        camera_id: id.clone(),
        camera_name: cam_name.clone(),
        status: "running".to_string(),
        current_frame: 0,
        total_frames: 0,
        progress_pct: 0.0,
        elapsed_sec: 0.0,
        estimated_total_sec: 0.0,
        remaining_sec: 0.0,
        error: None,
    };
    let entry = Arc::new(AnalysisJobEntry {
        status: parking_lot::RwLock::new(init_status.clone()),
        cancel_flag: Arc::new(AtomicBool::new(false)),
    });
    st.jobs.write().insert(job_id.clone(), entry.clone());

    let st_bg = st.clone();
    tokio::task::spawn_blocking(move || {
        let res = run_video_file_analysis_tracked(
            &st_bg,
            &video_path,
            &id,
            &cam_name,
            layout_profile,
            240,
            Some(entry.clone()),
            false,
        );
        if let Err(err) = res {
            let mut g = entry.status.write();
            if g.status != "cancelled" {
                g.status = "failed".to_string();
                g.error = Some(err.to_string());
            }
        }
    });

    Ok(Json(serde_json::to_value(init_status).unwrap()))
}

async fn get_job_status(
    State(st): State<Arc<AppState>>,
    Path(job_id): Path<String>,
) -> ApiResult<Json<serde_json::Value>> {
    let entry = st
        .jobs
        .read()
        .get(&job_id)
        .cloned()
        .ok_or_else(|| api_err(StatusCode::NOT_FOUND, "Islem bulunamadi."))?;
    let snap = entry.status.read().clone();
    Ok(Json(serde_json::to_value(snap).unwrap()))
}

async fn post_job_cancel(
    State(st): State<Arc<AppState>>,
    Path(job_id): Path<String>,
) -> ApiResult<Json<serde_json::Value>> {
    use std::sync::atomic::Ordering;
    let entry = st
        .jobs
        .read()
        .get(&job_id)
        .cloned()
        .ok_or_else(|| api_err(StatusCode::NOT_FOUND, "Islem bulunamadi."))?;
    entry.cancel_flag.store(true, Ordering::Relaxed);
    let snap = entry.status.read().clone();
    Ok(Json(serde_json::to_value(snap).unwrap()))
}

/// Fast on-demand KVKK head detection for live playback of long videos without slowing down offline analysis.
async fn post_kvkk_detect_heads(
    State(st): State<Arc<AppState>>,
    body: Bytes,
) -> ApiResult<Json<serde_json::Value>> {
    let frame = decode_jpeg(&body)
        .map_err(|_| api_err(StatusCode::UNPROCESSABLE_ENTITY, "Gecersiz JPEG kare."))?;
    let dets = tokio::task::spawn_blocking(move || {
        let persons = st.detector.detect(&frame, 0.28);
        let fw = frame.width.max(1) as f32;
        let fh = frame.height.max(1) as f32;
        let heads: Vec<[f32; 4]> = persons
            .into_iter()
            .map(|d| {
                let b = d.bbox;
                let bw = b.width();
                let bh = b.height().max(1.0);
                let head_frac = if (bw / bh) >= 0.52 { 0.40 } else { 0.28 };
                let head_h = (bh * head_frac).max(10.0);
                let pad_x = bw * 0.12;
                let x1 = (((b.x1 + pad_x) / fw).clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
                let y1 = ((b.y1 / fh).clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
                let x2 = (((b.x2 - pad_x) / fw).clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
                let y2 = (((b.y1 + head_h) / fh).clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
                [x1, y1, x2.max(x1 + 0.025), y2.max(y1 + 0.04)]
            })
            .collect();
        heads
    })
    .await
    .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(serde_json::json!({ "head_boxes": dets })))
}

async fn get_raw_videos(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let mut videos: Vec<String> = std::fs::read_dir(&st.raw_dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let p = e.path();
            let ext = p.extension()?.to_str()?.to_ascii_lowercase();
            if ["mp4", "avi", "mov", "webm", "mkv"].contains(&ext.as_str()) {
                Some(p.file_name()?.to_str()?.to_string())
            } else {
                None
            }
        })
        .collect();
    videos.sort();
    Json(serde_json::json!({ "videos": videos }))
}

async fn get_live_status(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let s = st.live_status.read().clone();
    Json(serde_json::to_value(s).unwrap())
}

#[derive(Deserialize)]
struct LiveStartReq {
    source: String,
    camera_id: Option<String>,
    camera_name: String,
    profile: BusinessProfile,
    #[serde(default = "default_live_fps")]
    sample_fps: f32,
}

fn default_live_fps() -> f32 {
    4.0
}

async fn post_live_start(
    State(st): State<Arc<AppState>>,
    Json(req): Json<LiveStartReq>,
) -> ApiResult<Json<serde_json::Value>> {
    let slug: String = req
        .camera_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
        .take(22)
        .collect();
    let cam_id = req
        .camera_id
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("live_{}", slug.trim_matches('_')));
    let status = start_live_worker(
        st,
        req.source,
        cam_id,
        req.camera_name,
        req.profile,
        req.sample_fps,
    )
    .map_err(|e| api_err(StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok(Json(serde_json::to_value(status).unwrap()))
}

async fn post_live_stop(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let status = stop_live_worker(&st);
    Json(serde_json::to_value(status).unwrap())
}

async fn post_live_push_frame(
    State(st): State<Arc<AppState>>,
    body: Bytes,
) -> ApiResult<Json<serde_json::Value>> {
    let frame = decode_jpeg(&body)
        .map_err(|_| api_err(StatusCode::UNPROCESSABLE_ENTITY, "Gecersiz JPEG kare."))?;
    if let Some(ctrl) = st.live_control.read().as_ref() {
        *ctrl.pushed_frame.lock() = Some(frame);
    }
    Ok(Json(serde_json::json!({ "ok": true })))
}

async fn get_live_mjpeg(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(4);
    tokio::spawn(async move {
        loop {
            let maybe_jpg = { st.latest_jpegs.read().get(&id).cloned() };
            if let Some(jpg) = maybe_jpg {
                let mut chunk = Vec::with_capacity(jpg.len() + 96);
                chunk.extend_from_slice(
                    format!(
                        "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
                        jpg.len()
                    )
                    .as_bytes(),
                );
                chunk.extend_from_slice(&jpg);
                chunk.extend_from_slice(b"\r\n");
                if tx.send(Ok(Bytes::from(chunk))).await.is_err() {
                    break;
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(120)).await;
            let still_running = { st.live_status.read().running };
            if !still_running {
                break;
            }
        }
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    Response::builder()
        .status(StatusCode::OK)
        .header(
            header::CONTENT_TYPE,
            "multipart/x-mixed-replace; boundary=frame",
        )
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap()
}

async fn get_sensors_status(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let occ = st.live_status.read().current_occupancy;
    let snap = st.sensor_hub.snapshot(occ);
    Json(serde_json::to_value(snap).unwrap())
}

async fn post_sensors_ingest(
    State(st): State<Arc<AppState>>,
    Json(pkt): Json<sensor_hub::SensorTelemetryPacket>,
) -> Json<serde_json::Value> {
    apply_sensor_packet(&st, &pkt);
    let occ = st.live_status.read().current_occupancy;
    let snap = st.sensor_hub.snapshot(occ);
    Json(serde_json::to_value(snap).unwrap())
}

async fn post_pos_upload(
    State(st): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> ApiResult<(StatusCode, Json<serde_json::Value>)> {
    let mut camera_id: Option<String> = None;
    let mut filename = "pos.csv".to_string();
    let mut csv_bytes: Option<Vec<u8>> = None;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| api_err(StatusCode::BAD_REQUEST, e.to_string()))?
    {
        match field.name().unwrap_or("") {
            "camera_id" => {
                if let Ok(t) = field.text().await {
                    let clean = t.trim().to_string();
                    if !clean.is_empty() {
                        camera_id = Some(clean);
                    }
                }
            }
            "file" => {
                if let Some(f) = field.file_name() {
                    filename = f.to_string();
                }
                let data = field
                    .bytes()
                    .await
                    .map_err(|e| api_err(StatusCode::BAD_REQUEST, e.to_string()))?;
                csv_bytes = Some(data.to_vec());
            }
            _ => {}
        }
    }

    let raw = csv_bytes.ok_or_else(|| api_err(StatusCode::BAD_REQUEST, "CSV dosyasi eksik."))?;
    let rows = parse_pos_csv(&raw)
        .map_err(|e| api_err(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?;
    let rec = db::insert_pos_upload(&st.db_path, &filename, camera_id.as_deref(), &rows)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok((StatusCode::CREATED, Json(serde_json::to_value(rec).unwrap())))
}

async fn get_pos_uploads(State(st): State<Arc<AppState>>) -> ApiResult<Json<serde_json::Value>> {
    let list = db::list_pos_uploads(&st.db_path)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::json!({ "uploads": list })))
}

#[derive(Deserialize, Default)]
struct PosQuery {
    camera_id: Option<String>,
    #[serde(default)]
    demo_mode: bool,
}

async fn get_pos_summary(
    State(st): State<Arc<AppState>>,
    Query(q): Query<PosQuery>,
) -> ApiResult<Json<serde_json::Value>> {
    let cam_ref = q.camera_id.as_deref().filter(|s| !s.is_empty());
    let txs = db::query_pos_transactions(&st.db_path, cam_ref)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let vis = cam_ref
        .and_then(|cid| db::get_snapshot(&st.db_path, cid).ok().flatten())
        .map_or(0, |s| s.unique_visitors);
    let summary = summarize_pos(&txs, vis, q.demo_mode);
    Ok(Json(serde_json::to_value(summary).unwrap()))
}

async fn get_daily_export(
    State(st): State<Arc<AppState>>,
    Query(q): Query<PosQuery>,
) -> ApiResult<Response> {
    let cam_id = match q.camera_id.filter(|s| !s.is_empty()) {
        Some(c) => c,
        None => db::list_cameras(&st.db_path)
            .ok()
            .and_then(|v| v.into_iter().next().map(|c| c.camera_id))
            .ok_or_else(|| api_err(StatusCode::NOT_FOUND, "Henuz analiz edilmis kamera yok."))?,
    };
    let snap = db::get_snapshot(&st.db_path, &cam_id)
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| api_err(StatusCode::NOT_FOUND, "Kamera verisi bulunamadi."))?;
    let txs = db::query_pos_transactions(&st.db_path, Some(&cam_id)).unwrap_or_default();
    let pos = summarize_pos(&txs, snap.unique_visitors, q.demo_mode);
    let bytes = export_eod_csv(&snap, &pos);
    let fname = format!("gun_sonu_raporu_{}.csv", cam_id);

    Ok((
        [
            (header::CONTENT_TYPE, "text/csv; charset=utf-8".to_string()),
            (
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{}\"", fname),
            ),
        ],
        bytes,
    )
        .into_response())
}

async fn ws_telemetry(
    ws: WebSocketUpgrade,
    State(st): State<Arc<AppState>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ws(socket, st))
}

async fn handle_ws(mut socket: WebSocket, st: Arc<AppState>) {
    let mut rx = st.ws_tx.subscribe();
    while let Ok(text) = rx.recv().await {
        if socket.send(Message::Text(text.into())).await.is_err() {
            break;
        }
    }
}
